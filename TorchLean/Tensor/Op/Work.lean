/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table

/-!
# The work of a registered operator

`Op.work o` is the static cost of one application of the registered operator `o`
(`TorchLean.Op`): its FLOPs and its transcendental evaluations. TorchLean's profiler puts it on
every operator span (`TorchLean.Profiler.op`), with the bytes of the operator's input and output
ports (`Port.bytes`), so an operator's row shows its FLOPs and the bytes it read and wrote.

`Op.cost` gives the FLOPs and transcendentals by one match with an arm for every constructor of
`Op` and no wildcard, so a new operator does not compile until it has its arm, and the repository
lint (`scripts/checks/repo_lint.py`) checks that the arms name exactly the constructors.
`Port.bytes` is the size of a port at a given width of the scalar, computed from the port alone,
so it holds for every operator by definition.

The counts follow two conventions, which the arms do not mix within one operator:

- An operator built around contractions (`linear`, `matmul`, `scaledMatmul`, `contract`, `conv`,
  `convTranspose`, the attentions) counts 2 FLOPs per multiply-add of its contractions and
  nothing else: bias, scale, mask and softmax arithmetic are not counted, as in PyTorch's
  `torch.utils.flop_counter` (`mm`, `addmm`, `bmm`, the convolutions and scaled dot-product
  attention), whose formulas these arms reproduce. The exponentials of an attention's softmax are
  counted as transcendentals.
- Every other operator counts the operations of the formula in its docstring, per entry, as
  XLA's `HloCostAnalysis` counts elementwise operations: one FLOP for each addition,
  subtraction, multiplication, division, remainder, minimum, maximum, comparison, selection,
  rounding, absolute value, sign operation and bitwise operation, and one transcendental for
  each evaluation of a function the scalar computes by its library (exp, log and their variants,
  square and cube roots and reciprocal square roots, trigonometric and hyperbolic functions and
  their inverses, erf, the power, the special and the complex functions, each counted once).
  A reduction or scan of `k` entries into one counts `k - 1` steps. A sort along an axis of `k`
  entries counts `⌊log₂ k⌋` comparisons per entry, XLA's estimate. A real Fourier transform of
  length `n` counts `5 n ⌊log₂ n⌋ / 2` FLOPs, half the usual estimate for a complex one. Data
  movements, conversions, copies and random draws from a key count nothing; a normal draw counts
  the arithmetic of the Box-Muller transform.

`custom` has no FLOPs (`none`, shown as `?`): its program is not part of the operator value.
`Op.isSome_flops` says that every other operator has them, and `Op.flops_custom` that `custom`
has none.

These are definitions, a static model of each operator. No theorem ties them to what a kernel
executes, which may fuse, reorder or skip work.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Shape (size)

/-- The static cost of one application of an operator (`Op.work`). -/
structure Op.Work where
  /-- FLOPs, `none` when they are not counted (`custom`). -/
  flops : Option Nat
  /-- Evaluations of transcendental functions, counted apart from the FLOPs. -/
  transcendentals : Nat
  deriving DecidableEq, Repr, Inhabited

/-- The bytes of a port's elements when a scalar takes `scalarBytes`: a Boolean takes one byte, an
integer word of `width` bits `⌈width / 8⌉` bytes, and an index tuple one 64-bit word per
component, PyTorch's index dtype, in the layout of `Port.irShape`. -/
def Port.bytes (p : Port) (scalarBytes : Nat) : Nat :=
  match p.kind with
  | .scalar _ => p.shape.size * scalarBytes
  | .bool => p.shape.size
  | .integer _ width => p.shape.size * ((width + 7) / 8)
  | .index _ => p.irShape.size * 8

namespace Op.Work

/-- The FLOPs and transcendentals of `n` entries that each cost `f` FLOPs and `t`
transcendentals. -/
def each (n f t : Nat) : Option Nat × Nat := (some (f * n), t * n)

/-- The steps that fold every fiber of `s` along `dim` into one entry: `k - 1` per fiber of `k`
entries. -/
def along {s : Shape} (dim : Fin s.rank) : Nat := s.size - s.size / s.extent dim

/-- The comparisons of sorting every fiber of `s` along `dim`: `⌊log₂ k⌋` per entry for fibers of
`k` entries. -/
def sorting {s : Shape} (dim : Fin s.rank) : Nat := s.size * (s.extent dim).log2

/-- The FLOPs of the real Fourier transforms of length `n` of the fibers of `s` along `dim`:
`5 n ⌊log₂ n⌋ / 2` each. -/
def fourier {s : Shape} (dim : Fin s.rank) (n : Nat) : Nat :=
  s.size / s.extent dim * (5 * n * n.log2 / 2)

/-- The FLOPs and transcendentals of a loss over `n` entries that each cost `f` FLOPs and `t`
transcendentals, with one addition per entry for the reduction; the division of a mean is not
counted. -/
def loss (n f t : Nat) : Option Nat × Nat := each n (f + 1) t

end Op.Work

open Op.Work in
/-- The FLOPs and transcendentals of one application of `o`, by the conventions of the module
docstring. One arm per constructor and no wildcard: a new constructor needs its own arm. -/
def Op.cost : {ins outs : List Port} → Op ins outs → Option Nat × Nat
  | _, _, .relu (s := s) => each s.size 1 0
  | _, _, .sigmoid (s := s) => each s.size 0 1
  | _, _, .tanh (s := s) => each s.size 0 1
  | _, _, .exp (s := s) => each s.size 0 1
  | _, _, .abs (s := s) => each s.size 1 0
  | _, _, .sqrt (s := s) .. => each s.size 0 1
  | _, _, .sin (s := s) => each s.size 0 1
  | _, _, .cos (s := s) => each s.size 0 1
  | _, _, .neg (s := s) .. => each s.size 1 0
  | _, _, .add (s := s) .. => each s.size 1 0
  | _, _, .mul (s := s) .. => each s.size 1 0
  | _, _, .maximum (s := s) .. => each s.size 1 0
  | _, _, .log (s := s) => each s.size 0 1
  | _, _, .detach (s := s) => each s.size 0 0
  | _, _, .straightThrough (s := s) => each s.size 0 0
  -- `log (1 + exp (x β)) / β`, and at the linear tail a comparison and a selection more.
  | _, _, .softplus (s := s) tail => each s.size (match tail with | .smooth => 2 | .linear => 4) 2
  | _, _, .silu (s := s) => each s.size 1 1
  | _, _, .square (s := s) => each s.size 1 0
  | _, _, .reciprocal (s := s) => each s.size 1 0
  | _, _, .sub (s := s) .. => each s.size 1 0
  -- A rounding division divides, then rounds.
  | _, _, .div (s := s) rounding .. =>
      each s.size (match rounding with | .none => 1 | .trunc => 2 | .floor => 2) 0
  | _, _, .minimum (s := s) .. => each s.size 1 0
  | _, _, .cumsum dim .. => (some (along dim), 0)
  -- `log (softplus x + ε)`: the softplus, an addition and a logarithm.
  | _, _, .safeLogSoftplus (s := s) => each s.size 2 3
  -- One comparison per bound.
  | _, _, .clamp (s := s) bounds .. =>
      each s.size (match bounds with | .below => 1 | .above => 1 | .both => 2) 0
  | _, _, .scale (s := s) => each s.size 1 0
  -- A comparison, `x * scale` or `expm1 (x * input_scale) * (alpha * scale)`, and a selection.
  | _, _, .elu (s := s) => each s.size 5 1
  | _, _, .leakyReLU (s := s) => each s.size 3 0
  -- The maximum, a subtraction, an exponential, the sum and a division.
  | _, _, .softmax (s := s) dim => (some (2 * along dim + 2 * s.size), s.size)
  -- The maximum, a subtraction, an exponential, the sum, a logarithm per fiber, a subtraction.
  | _, _, .logSoftmax (s := s) dim =>
      (some (2 * along dim + 2 * s.size), s.size + s.size / s.extent dim)
  | _, _, .linear (lead := lead) (inDim := i) (outDim := o) => (some (2 * lead.size * i * o), 0)
  | _, _, .attentionFromScores (batch := b) (rows := r) (keys := k) (width := w) .. =>
      (some (2 * b.size * r * k * w), b.size * r * k)
  | _, _, .sort dim .. => (some (sorting dim), 0)
  | _, _, .topk _ dim .. => (some (sorting dim), 0)
  | _, _, .gather .. => (some 0, 0)
  | _, _, .rand .. => (some 0, 0)
  -- `sqrt (-2 log u₁) cos (2π u₂)`.
  | _, _, .randn (s := s) .. => each s.size 3 3
  | _, _, .sign (s := s) => each s.size 1 0
  | _, _, .floor (s := s) => each s.size 1 0
  | _, _, .ceil (s := s) => each s.size 1 0
  | _, _, .round (s := s) => each s.size 1 0
  | _, _, .trunc (s := s) => each s.size 1 0
  | _, _, .frac (s := s) => each s.size 2 0
  | _, _, .rsqrt (s := s) => each s.size 0 1
  | _, _, .exp2 (s := s) => each s.size 0 1
  | _, _, .expm1 (s := s) => each s.size 0 1
  | _, _, .log2 (s := s) => each s.size 0 1
  | _, _, .log10 (s := s) => each s.size 0 1
  | _, _, .log1p (s := s) => each s.size 0 1
  | _, _, .tan (s := s) => each s.size 0 1
  | _, _, .asinh (s := s) => each s.size 0 1
  | _, _, .acosh (s := s) => each s.size 0 1
  | _, _, .atanh (s := s) => each s.size 0 1
  | _, _, .atan (s := s) => each s.size 0 1
  | _, _, .asin (s := s) => each s.size 0 1
  | _, _, .acos (s := s) => each s.size 0 1
  | _, _, .erf (s := s) => each s.size 0 1
  | _, _, .atan2 (s := s) => each s.size 0 1
  | _, _, .fmod (s := s) => each s.size 1 0
  | _, _, .remainder (s := s) .. => each s.size 1 0
  | _, _, .hypot (s := s) => each s.size 0 1
  | _, _, .copysign (s := s) => each s.size 1 0
  | _, _, .fmax (s := s) => each s.size 1 0
  | _, _, .fmin (s := s) => each s.size 1 0
  -- Three tests and three selections.
  | _, _, .nanToNum (s := s) => each s.size 6 0
  | _, _, .select (s := s) .. => each s.size 1 0
  -- `a + w (b - a)`, `x + v a b` and `x + v a / b`.
  | _, _, .lerp (s := s) => each s.size 3 0
  | _, _, .addcmul (s := s) => each s.size 3 0
  | _, _, .addcdiv (s := s) => each s.size 3 0
  | _, _, .mulDiv (s := s) => each s.size 2 0
  -- `mulDiv da b c + mulDiv a db c - mulDivSquare dc a b c`.
  | _, _, .mulDivTangent (s := s) => each s.size 10 0
  -- The `3 ^ k` products of the coefficient tree, a multiplication and an addition each.
  | _, _, .mulDivJet (s := s) k .. => each s.size (2 * 3 ^ k) 0
  -- `x Φ(x)` through `erf`, or through `tanh` of a cubic.
  | _, _, .gelu (s := s) approximate =>
      each s.size (match approximate with | .none => 4 | .tanh => 7) 1
  | _, _, .sinh (s := s) => each s.size 0 1
  | _, _, .cosh (s := s) => each s.size 0 1
  | _, _, .safeInv (s := s) => each s.size 2 0
  | _, _, .smoothAbs (s := s) => each s.size 2 1
  | _, _, .safeDiv (s := s) => each s.size 2 0
  -- A power of the scalar is a transcendental, of an integer word one FLOP.
  | _, _, .pow (s := s) e .. =>
      let scalar := match e with | .scalar => true | .integer .. => false
      each s.size (if scalar then 0 else 1) (if scalar then 1 else 0)
  | _, _, .cumprod dim .. => (some (along dim), 0)
  | _, _, .cummax dim .. => (some (along dim), 0)
  | _, _, .cummin dim .. => (some (along dim), 0)
  | _, _, .mseLoss (s := s) .. => loss s.size 2 0
  | _, _, .l1Loss (s := s) .. => loss s.size 2 0
  -- A subtraction, an absolute value, a comparison, the two branches and a selection.
  | _, _, .huberLoss (s := s) .. => loss s.size 6 0
  -- `max 0 (1 - x y)`.
  | _, _, .hingeLoss (s := s) .. => loss s.size 3 0
  -- `exp x - y x`.
  | _, _, .poissonNLLLoss (s := s) .. => loss s.size 2 1
  | _, _, .logCoshLoss (s := s) .. => loss s.size 1 2
  -- Two clamps by `ε`, two logarithms and `-(y log x + (1 - y) log (1 - x))`.
  | _, _, .binaryCrossEntropy (s := s) .. => loss s.size 9 2
  -- `max x 0 - x y + log1p (exp (-|x|))`, per entry.
  | _, _, .binaryCrossEntropyWithLogits (s := s) => each s.size 6 2
  -- Three products summed per entry; two roots, a guard, a product, a division and `1 -` per
  -- fiber.
  | _, _, .cosineLoss (s := s) dims keepdim =>
      (some (6 * s.size + 5 * (s.reduce dims keepdim).size), 2 * (s.reduce dims keepdim).size)
  -- `logSoftmax` of the logits, or the clamp and logarithm of the probabilities, then the product
  -- with the target and the sum.
  | _, _, .crossEntropy (s := s) dim _ input =>
      let logits := match input with | .logits => true | .probabilities => false
      (some (if logits then 2 * along dim + 4 * s.size else 4 * s.size),
        if logits then s.size + s.size / s.extent dim else s.size)
  -- `softmax` of the teacher, `logSoftmax` of the student, the product and the sum.
  | _, _, .distillLoss (s := s) dim .. =>
      (some (4 * along dim + 6 * s.size), 2 * s.size + s.size / s.extent dim)
  | _, _, .reshape .. => (some 0, 0)
  | _, _, .permute .. => (some 0, 0)
  | _, _, .broadcast .. => (some 0, 0)
  | _, _, .fullLike .. => (some 0, 0)
  -- The comparison `u ≥ p`, `1 - p`, the division and the selection.
  | _, _, .dropout (s := s) => each s.size 4 0
  | _, _, .embedding .. => (some 0, 0)
  | _, _, .matmul (batch := b) (m := m) (n := n) (p := p) .. => (some (2 * b.size * m * n * p), 0)
  | _, _, .scaledMatmul (batch := b) (m := m) (n := n) (p := p) .. =>
      (some (2 * b.size * m * n * p), 0)
  -- Each output entry folds the kernel's input features of its group and its window.
  | _, _, .conv (k := k) (y := y) dims .. =>
      (some (2 * y.size * (k.size / k.extent (dims.kernel 0))), 0)
  -- Each input entry reaches the kernel's output features of its group and its window.
  | _, _, .convTranspose (s := s) (k := k) dims .. =>
      (some (2 * (s.size / s.extent (dims.input 1)) * k.size), 0)
  -- `k - 1` steps for a window of `k` cells, and a division more for an average.
  | _, _, .pool (s := s) op window ceilMode .. =>
      let cells := (s.poolWindow window).size
      let steps := match op with
        | .sum => cells - 1 | .max => cells - 1 | .min => cells - 1 | .avg .. => cells
      (some ((s.pool window ceilMode).size * steps), 0)
  -- `τ log Σ exp (x / τ)` per window.
  | _, _, .smoothMaxPool (s := s) window ceilMode =>
      let out := (s.pool window ceilMode).size
      let cells := (s.poolWindow window).size
      (some (2 * out * cells + out), out * cells + out)
  -- Per entry the mean, the centering, the square, the variance, the normalization, the scale
  -- and the shift; per row two divisions and the epsilon; one reciprocal root per row.
  | _, _, .layerNorm (seqLen := rows) (x := x) .. => (some (7 * x.size + 3 * rows), rows)
  | _, _, .batchNorm (s := s) dim => (some (7 * s.size + 3 * s.extent dim), s.extent dim)
  | _, _, .batchNormRunning (s := s) dim => (some (4 * s.size + s.extent dim), s.extent dim)
  -- Three input projections, the scores, the weighted values and the output projection.
  | _, _, .multiheadAttention (batch := b) (n := n) (numHeads := h) (dModel := d)
      (headDim := w) .. =>
      (some (8 * b.size * n * d * (h * w) + 4 * b.size * n * n * (h * w)), b.size * h * n * n)
  | _, _, .eq (s := s) .. => each s.size 1 0
  | _, _, .ne (s := s) .. => each s.size 1 0
  | _, _, .lt (s := s) .. => each s.size 1 0
  | _, _, .le (s := s) .. => each s.size 1 0
  | _, _, .gt (s := s) .. => each s.size 1 0
  | _, _, .ge (s := s) .. => each s.size 1 0
  | _, _, .isNaN (s := s) => each s.size 1 0
  | _, _, .isInf (s := s) => each s.size 1 0
  | _, _, .isFinite (s := s) => each s.size 1 0
  | _, _, .logicalNot (s := s) => each s.size 1 0
  | _, _, .logicalAnd (s := s) => each s.size 1 0
  | _, _, .logicalOr (s := s) => each s.size 1 0
  | _, _, .logicalXor (s := s) => each s.size 1 0
  | _, _, .bitwiseAnd (s := s) => each s.size 1 0
  | _, _, .bitwiseOr (s := s) => each s.size 1 0
  | _, _, .bitwiseXor (s := s) => each s.size 1 0
  | _, _, .bitwiseNot (s := s) => each s.size 1 0
  | _, _, .bitwiseLeftShift (s := s) => each s.size 1 0
  | _, _, .shiftRight (s := s) .. => each s.size 1 0
  | _, _, .populationCount (s := s) => each s.size 1 0
  | _, _, .countLeadingZeros (s := s) => each s.size 1 0
  | _, _, .mulhi (s := s) => each s.size 1 0
  | _, _, .bitcast .. => (some 0, 0)
  | _, _, .cbrt (s := s) => each s.size 0 1
  | _, _, .special (s := s) .. => each s.size 0 1
  | _, _, .nextafter (s := s) => each s.size 1 0
  | _, _, .frexp (s := s) => each s.size 1 0
  | _, _, .fma (s := s) => each s.size 2 0
  | _, _, .complexUnary (s := s) .. => each s.size 0 1
  -- `exp (w log z)`: a complex logarithm, a complex product and a complex exponential.
  | _, _, .complexPow (s := s) => each s.size 6 2
  | _, _, .argmax dim .. => (some (along dim), 0)
  | _, _, .argmin dim .. => (some (along dim), 0)
  | _, _, .flip .. => (some 0, 0)
  | _, _, .broadcastedIota .. => (some 0, 0)
  | _, _, .cast .. => (some 0, 0)
  | _, _, .encodeIndex .. => (some 0, 0)
  | _, _, .decodeIndex .. => (some 0, 0)
  | _, _, .scaledDotProductAttention (batch := b) (rows := r) (keys := k) (depth := d)
      (width := w) .. => (some (2 * b.size * r * k * (d + w)), b.size * r * k)
  -- `k - 1` steps for each output entry of `k` entries.
  | _, _, .reduce (s := s) _ dims keepdim .. => (some (s.size - (s.reduce dims keepdim).size), 0)
  -- The sum, then one division per output entry.
  | _, _, .mean (s := s) dims keepdim .. =>
      (some (s.size - (s.reduce dims keepdim).size + (s.reduce dims keepdim).size), 0)
  | _, _, .contract (s := s) (t := t) dims batchDims .. =>
      (some (2 * (s.contract t dims batchDims).size * size ((dims.map Prod.fst).map s.extent)), 0)
  -- `softmax` of the allowed entries, with a selection per entry.
  | _, _, .maskedSoftmax (s := s) dim => (some (2 * along dim + 3 * s.size), s.size)
  | _, _, .slice .. => (some 0, 0)
  | _, _, .pad .. => (some 0, 0)
  | _, _, .indexAt .. => (some 0, 0)
  | _, _, .cat .. => (some 0, 0)
  -- One step per update, none for a replacement.
  | _, _, .scatter (s := s) (t := t) rule dims .. =>
      (some (match rule with | .replace => 0 | .reduce .. => (t ++ s.eraseAxes dims).size), 0)
  | _, _, .topkMask dim .. => (some (sorting dim), 0)
  | _, _, .bernoulli (s := s) .. => each s.size 1 0
  | _, _, .rfft dim n .. => (some (fourier dim n), 0)
  | _, _, .irfft dim n .. => (some (fourier dim n), 0)
  -- `h t = a t * h (t - 1) + b t * x t`.
  | _, _, .selectiveScan (s := s) .. => each s.size 3 0
  | _, _, .custom .. => (none, 0)

/-- The work of one application of `o`: its FLOPs and transcendentals (`Op.cost`). -/
def Op.work {ins outs : List Port} (o : Op ins outs) : Op.Work where
  flops := o.cost.1
  transcendentals := o.cost.2

/-- Every operator but `custom` has its FLOPs counted. -/
theorem Op.isSome_flops {ins outs : List Port} (o : Op ins outs)
    (h : ∀ name inputs output, (⟨ins, outs, o⟩ : Σ ins outs, Op ins outs) ≠
      ⟨_, _, .custom name inputs output⟩) : o.work.flops.isSome := by
  cases o <;> first | rfl | exact absurd rfl (h _ _ _)

/-- `custom` has no FLOPs counted: its program is not part of the operator value. -/
theorem Op.flops_custom (name : String) (inputs : List Shape) (output : Shape) :
    (Op.custom name inputs output).work.flops = none := rfl

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Softmax
public import TorchLean.Tensor.Rescale

/-!
# Loss functions (spec layer)

Common training losses, each taking tensors of any shape `s` to a scalar, and their gradients.
Most follow PyTorch's split into an elementwise loss and a reduction (`Loss.Reduction`): the
elementwise terms are added in row-major order, the sum being the loss at `reduction := .sum`, and
at `.mean`, the default, that sum is divided once by the entry count `meanDenominator s`, which is
one for a shape with no entries. `Loss.Reduction.reduce` reduces the terms, and
`Loss.Reduction.spread` divides the elementwise gradients by the same count at `.mean`, for
`l1Loss`, `huberLoss`, `hingeLoss`, `poissonNLLLoss`, `logCoshLoss` and `binaryCrossEntropy`;
`mseLoss` (in `TorchLean.Tensor.Reduce`) adds a branch for an overflowing sum. The pullbacks of
`poissonNLLLoss`, `binaryCrossEntropy` and cross-entropy at a cotangent per entry are the gradient
times the cotangent; where that product is not finite, each entry is computed at the cotangent
before the division (`Tensor.seededPullback`). The losses with a class axis
(`crossEntropy`, `distillLoss`) divide by the number of slices orthogonal to it
(`axisMeanDenominator`) at `.mean` and return the plain sum at `.sum`.

We wrote the losses by hand. Five follow the PyTorch 2.8 docs of their modules at the default
`reduction='mean'`: `torch.nn.MSELoss`, `torch.nn.L1Loss`, `torch.nn.HuberLoss`,
`torch.nn.PoissonNLLLoss` and `torch.nn.BCELoss`. The Huber term is the one of Huber, "Robust
Estimation of a Location Parameter", Ann. Math. Statist. 35(1):73-101, 1964
(https://doi.org/10.1214/aoms/1177703732). Binary cross-entropy is where we part ways with torch:
`Loss.BinaryCrossEntropy.term` clips the probability into `[epsilon, 1 - epsilon]`, with the default
`Algebraic.defaultEpsilon` (`1e-6` for `Float`), while `BCELoss` clamps each logarithm at `-100`.
Its logits form `Tensor.binaryCrossEntropyWithLogits` is elementwise and unreduced, and drops a
term of zero weight, so a correct infinite logit costs zero.

Cross-entropy of logits takes its log-probabilities from the log-softmax with the two-level
normalizer, `LogSoftmax.twoLevelVec` (`TorchLean.Tensor.Layers.Softmax`). It computes
`LogSoftmax.vec`, the shift by the largest logit followed by `log1p` of the summed exponentials of
the other classes, unless `LogSoftmax.isTwoLevelCandidate` holds: another class exists, neither the
largest logit nor the runner-up is infinite, that computed sum is zero, and the computed exponential
of the log-sum-exp of the other classes and every entry of the two-level result are finite. Then it
takes the two-level normalizer of Barron, Gnanapragasam and Tschannen, "A Fix for Softmax and
Cross-Entropy" (2026, arXiv:2610.31642). For finite logits in an IEEE format, an entry of the
two-level result is negative when it, its shifted logit and that computed exponential are finite
and the exponential is positive (`Roundoff.CrossEntropy.twoLevel_neg`), with no condition on the
computed tail.

The student gradient against teacher logits (`distillLossBackward`) uses logit differences,
centering, and a residual correction as in eq. (9) of Sec. 3 of that paper, falling back to
`q - p` where the log-ratio has magnitude at least one, as they do. Its near-field expression
retains small gradients that would be lost by subtracting two independently rounded probability
vectors.
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean
open TorchLean.Tensor Shape

variable {α : Type} [Storage α] [Context α]

/-- `weight * value`, and `0` at a zero weight even where `value` is infinite or NaN, so a term of
zero weight drops out of a weighted sum of logarithms: `0 * log 0` is `0`, as in `torch.xlogy`. The
weight is zero by `Algebraic.isZero` (`Algebraic.weightedMul`). Dual numbers test the primal and
the tangent of the weight separately: a weight with a zero primal and a nonzero tangent `w'` gives
the primal `0` and the tangent `w' value`. -/
def Loss.weightedLog {α : Type} [Algebraic α] (weight value : α) : α :=
  Algebraic.weightedMul weight value

/-- Weight a difference, distributing the multiplication when subtraction overflows.
Ordinary finite differences keep their evaluation order. For opposite-sign finite operands,
weighting each operand first can keep the result representable without halving small tangents. -/
def Tensor.weightedDifference {α : Type} [Zero α] [Sub α] [Mul α] [BEq α]
    (weight left right : α) : α :=
  let difference := left - right
  if difference - difference == 0 then weight * difference
  else weight * left - weight * right

/-- Totalized denominator for a mean over the slices orthogonal to `dim`: the number of entries of
`s` with axis `dim` removed, or one when there are none (`meanDenominator`).

Classification losses sum along the class axis `dim` and average over every other axis. A class
vector has one slice, a `(batch, classes)` matrix with class axis `1` has `batch` slices, and the
class axis can sit anywhere in the shape. -/
def Tensor.axisMeanDenominator (s : Shape) (dim : Fin s.rank) : Nat :=
  meanDenominator (s.eraseIdx dim)

/-- A mean over slices divides by a positive count. -/
theorem Tensor.axisMeanDenominator_pos (s : Shape) (dim : Fin s.rank) :
    0 < axisMeanDenominator s dim :=
  Tensor.meanDenominator_pos _

/-- Divide a classification loss once by the number of slices orthogonal to `dim`. -/
def Tensor.meanOverAxisSlices {α : Type} [Context α] {s : Shape} (dim : Fin s.rank) (x : α) : α :=
  Algebraic.divNat x (axisMeanDenominator s dim)

/-- The loss of the elementwise terms `terms` under `reduction`: their row-major sum `Tensor.sum`
at `.sum`, and that sum divided once by `meanDenominator s` at `.mean`. -/
def Loss.Reduction.reduce (reduction : Loss.Reduction) {s : Shape} (terms : Tensor α s) : α :=
  match reduction with
  | .mean => Algebraic.divNat (Tensor.sum terms) (meanDenominator s)
  | .sum => Tensor.sum terms

/-- The gradient of `reduction.reduce` composed with elementwise terms whose derivatives are
`grads`: `grads` at `.sum`, and each of them divided once by `meanDenominator s` at `.mean`. -/
def Loss.Reduction.spread (reduction : Loss.Reduction) {s : Shape} (grads : Tensor α s) :
    Tensor α s :=
  match reduction with
  | .mean => Tensor.map (Algebraic.divNat · (meanDenominator s)) grads
  | .sum => grads

/-- The pullback of a loss at the cotangent `seed` of each entry, from its gradient `gradient`, the
division `spread` of its reduction and its entries `entries u` at a cotangent `u` before that
division: `gradient * seed` where an entry of that is finite (`Tensor.orFinite`), else
`spread (entries seed)` where that is, else `entries (spread seed)`. The entries never round a
gradient entry alone, so a small seed keeps them in range where the gradient overflows. Dividing
the seed keeps them in range where the entry at the whole seed overflows: the binary cross-entropy
of two binary16 predictions `2 ^ -16` of target one at `.mean` and the seed one gives `-32768`,
where the entry at the seed one, `-65536`, overflows. The seed is divided last, since a small seed
divided first underflows. -/
def Tensor.seededPullback {s : Shape} (gradient seed : Tensor α s)
    (spread entries : Tensor α s → Tensor α s) : Tensor α s :=
  Tensor.orFinite (gradient * seed) fun _ =>
    Tensor.orFinite (spread (entries seed)) fun _ => entries (spread seed)

/-- Derivative of `Tensor.mseLoss predicted target reduction` with respect to `predicted`, PyTorch's
`MSELoss` with that `reduction`: `d + d` at each difference `d` at `.sum`, and `2 d / n` at
`.mean`, for `n = meanDenominator s`. At `.mean` a finite `d + d` is divided once by `n`, and
otherwise `d / n` is doubled. In an IEEE binary format (rounding to nearest, gradual underflow,
overflow to infinity) both give `2 d / n` rounded once, because a finite `d + d` is exact and so is
doubling `d / n` for `n ≥ 2`. The one exception is an overflowing
`d + d` with a subnormal `d / n`, which needs `n > 2 ^ (emax - emin)`: `2 ^ 253` in binary32,
`2 ^ 2045` in binary64. The upstream gradient multiplies this result afterwards, so at `.sum` an
overflowing `d + d` stays infinite where `2 d g` is finite: binary16 `d = 40000` and `g = 1/4` give
`+∞` where the gradient is `20000`. -/
def Tensor.mseLossBackward {α : Type} [Storage α] [Context α]
    {s : Shape} (predicted target : Tensor α s) (reduction : Loss.Reduction := .mean) :
    Tensor α s :=
  match reduction with
  | .mean =>
      Tensor.map (fun d =>
        let twice := d + d
        if Context.isFinite twice then Algebraic.divNat twice (meanDenominator s)
        else
          let quotient := Algebraic.divNat d (meanDenominator s)
          quotient + quotient) (predicted - target)
  | .sum => Tensor.map (fun d => d + d) (predicted - target)

/-- Absolute error: `|predicted - target|` at every entry, averaged at `reduction := .mean`, the
default, and summed at `.sum` (PyTorch's `L1Loss` with its `reduction`). -/
def Tensor.l1Loss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : α :=
  reduction.reduce (Tensor.abs (predicted - target))

/-- The derivative of `l1Loss predicted target reduction` with respect to `predicted`: the sign of
each difference, `+0` at a zero or a NaN, divided by the number of entries at `.mean`. A NaN
target thus gives `+0` where the loss is NaN. -/
def Tensor.l1LossBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let diff := predicted - target
  -- The sign below is `+0` at both zeros (a subgradient of `|d|`) and at a NaN difference, where
  -- `Context.sign`, and so `Op.abs`'s pullback, gives a NaN.
  let grad :=
    Tensor.map (fun x => if x > (0 : α) then (1 : α) else if x < (0 : α) then -(1 : α) else (0 : α))
      diff
  reduction.spread grad

/-- The Huber loss of one prediction against its target with threshold `delta` (PyTorch's
`HuberLoss` before its reduction): at the magnitude `x` of the difference, `(x / 2) * x` below
`delta` and `delta * (x - delta / 2)` otherwise. Where a finite prediction and target have an
overflowing difference and `delta > 0`, the linear branch weights both operands before subtracting
(`weightedDifference`). -/
def Loss.Huber.term (predicted target : α) (delta : α := 1) : α :=
  let difference := predicted - target
  let x := Algebraic.abs difference
  if x < delta then
    -- Halve before squaring so a representable half-square need not overflow first.
    (x / 2) * x
  else
    let direct := delta * (x - delta / 2)
    if difference - difference == 0 || !(delta > 0) then direct
    else
      let weighted := Algebraic.abs (weightedDifference delta predicted target)
      if weighted - weighted == 0 then weighted - (delta / 2) * delta
      else direct

/--
Huber loss with transition parameter `delta`, in PyTorch's `HuberLoss` convention, which differs
from `SmoothL1Loss` by a factor of `delta`. Each entry is `Loss.Huber.term`, for the residual
$d=\mathtt{pred}-\mathtt{target}$:

- if $\lvert d\rvert<\delta$: $\tfrac12d^2$
- otherwise: $\delta(\lvert d\rvert-\tfrac12\delta)$

The entries are averaged at `reduction := .mean`, the default, and summed at `reduction := .sum`.
The Huber interpretation requires `delta > 0`. Nonfinite inputs, and losses or sums too large to
represent, give nonfinite results.
-/
def Tensor.huberLoss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (delta : α := (1 : α)) (reduction : Loss.Reduction := .mean) : α :=
  reduction.reduce (zipWith (fun p t => Loss.Huber.term p t delta) predicted target)

/-- The derivative of `huberLoss predicted target delta reduction` with respect to `predicted` at
each difference `d`: `d` where `|d| < delta`, else `delta` or `-delta` by the sign of `d`, and `+0`
at a NaN `d` (where the loss is NaN) and at `d = ±0` when `delta` is zero, negative or NaN. It is
divided by the number of entries at `.mean`. -/
def Tensor.huberLossBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (delta : α := (1 : α)) (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let diff := predicted - target
  -- Both pieces have the slope `d` at `|d| = delta`, so the loss is differentiable there.
  let grad :=
    Tensor.map (fun d =>
      let ad := if d > (0 : α) then d else -d
      if ad < delta then d
      else if d > (0 : α) then delta
      else if d < (0 : α) then -delta
      -- Reached at a NaN `d`, and at `d = ±0` when `delta` is zero, negative or NaN. A NaN `d` or
      -- `delta` makes the loss NaN, and at the other zeros `+0` lies between the one-sided slopes
      -- `delta` and `-delta`.
      else (0 : α)
    ) diff
  reduction.spread grad

namespace Loss.CrossEntropy

/-- Target-weighted log-probabilities of one class vector, from the log-probabilities
`normalizer.vec logits`, by default those of `LogSoftmax.twoLevelVec`. Where an unweighted
log-probability is not finite, as where the gap between the largest logit and this one overflows,
the weighted term is rebuilt from the logits: the negated sum of the weight times the shifted
normalizer, minus the log-probability at the pivot, and the weighted gap between the largest logit
and this one (`weightedDifference`), which weights both logits before subtracting where their
difference overflows. -/
def vectorTerms {n : Nat} (logits target : Tensor α [n])
    (normalizer : LogSoftmax.Normalizer := .twoLevel) : Tensor α [n] :=
  match n with
  | 0 => logits
  | n + 1 =>
      let logp := normalizer.vec logits
      let pivot : Fin (n + 1) := Softmax.pivot logits
      let largest := logits.getScalar pivot
      let normalizer := -logp.getScalar pivot
      Tensor.ofFn fun i =>
        let weight := target.getScalar i
        let value := logp.getScalar i
        if value - value == 0 then weight * value
        else -(weight * normalizer + weightedDifference weight largest (logits.getScalar i))

/-- Apply the weighted-log-probability calculation `vectorTerms` with `normalizer` independently
to each final-axis vector. -/
def innermostTerms : {s : Shape} → Tensor α s → Tensor α s →
    (normalizer : LogSoftmax.Normalizer := .twoLevel) → Tensor α s
  | .scalar, _, _, _ => Tensor.scalar 0
  | .dim _ .scalar, logits, target, normalizer => vectorTerms logits target normalizer
  | .dim _ inner, logits, target, normalizer => Tensor.stackLeading fun i =>
      innermostTerms (s := inner) (Tensor.unstack logits i) (Tensor.unstack target i) normalizer

/-- Weighted log-probabilities with the classes along `dim`, in the layout of the input:
`innermostTerms` on every pair of fibers along `dim`, computed by moving `dim` last, applying the
last-axis kernel and moving it back. -/
def terms {s : Shape} (dim : Fin s.rank) (logits target : Tensor α s) : Tensor α s :=
  Tensor.alongAxis₂ dim (fun x y => innermostTerms x y) logits target

/-- Entry `c` of `terms dim logits target` is the entry of `vectorTerms` on the fibers of `logits`
and `target` through `c`, at the position of `c` along `dim`. -/
theorem terms_apply {s : Shape} (dim : Fin s.rank) (logits target : Tensor α s) (c : s.Coord) :
    terms dim logits target c =
      (vectorTerms (logits.fiber dim c) (target.fiber dim c)).getScalar
        (Coord.axisEquiv dim (shape := s) c).1 :=
  Tensor.alongAxis₂_apply (fun x y => innermostTerms x y) (fun _ _ => rfl) dim logits target c

end Loss.CrossEntropy

/-- Cross-entropy against a fixed teacher's logits along `dim`: minus the flat row-major sum of the
teacher-weighted student log-probabilities, divided by the number of class slices at `.mean`.

The teacher enters as logits because they carry the information needed for small student-teacher
gradient differences, which probability targets lose. A zero teacher weight contributes zero even
where a student log-probability overflows to negative infinity (`Loss.weightedLog`). Where a
weighted log-probability is not finite, as where the gap between the student's largest logit and
another overflows, the term is that of cross-entropy against the teacher's softmax with the same
one-level normalizer (`Loss.CrossEntropy.vectorTerms`), which weights the two logits before taking
their gap, if that is finite (`Tensor.orFinite`). In binary64 the student `[H, -H]` at
`H = 2 ^ 1023` against a uniform teacher gives `H` at `.sum` and `.mean`. The teacher is held
fixed during differentiation.
-/
def Tensor.distillLoss {s : Shape} (dim : Fin s.rank) (student teacher : Tensor α s)
    (reduction : Loss.Reduction := .mean) : α :=
  let p := Tensor.softmax teacher dim
  let logq := Tensor.logSoftmax student dim
  let terms := Tensor.orFinite (zipWith Loss.weightedLog p logq) fun _ =>
    Tensor.alongAxis₂ dim (fun x w => Loss.CrossEntropy.innermostTerms x w .oneLevel) student p
  match reduction with
  | .mean => meanOverAxisSlices dim (-Tensor.sum terms)
  | .sum => -Tensor.sum terms

/-- Student gradient of `distillLoss dim student teacher reduction`, `q - p` for the student and
teacher softmaxes `q` and `p`, divided by `n = Tensor.axisMeanDenominator s dim` at `.mean`,
evaluated from logit differences.

The difference `student - teacher` is centered under the teacher distribution, and `expm1` and
`log1p` give its log-normalizer, leaving the log-ratio `log (q / p)`. Where the log-ratio lies in
`(-1, 1)`, the difference is computed as `p * expm1 (log (q / p))`, so near-equal logits never
subtract two rounded probabilities. Farther out it is the ordinary `q - p`, which avoids `0 * ∞`
from a small teacher weight times a large exponential. A final correction removes the residual
sum along `dim` in proportion to `q`.
-/
def Tensor.distillLossBackward {s : Shape} (dim : Fin s.rank) (student teacher : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let p := Tensor.softmax teacher dim
  let q := Tensor.softmax student dim
  let delta := student - teacher
  let shift := castShape (reduce .sum (p * delta) [dim] false) (Shape.reduce_singleton _ _)
  let d := delta - Tensor.broadcast shift s _ (s.eraseIdx_broadcastDims dim)
  let correction := Tensor.map Context.log1p
    (castShape (reduce .sum (p * Tensor.map Context.expm1 d) [dim] false)
      (Shape.reduce_singleton _ _))
  let logRatio := d - Tensor.broadcast correction s _ (s.eraseIdx_broadcastDims dim)
  let near := zipWith (fun weight ratio =>
    if Algebraic.abs ratio < 1 then weight * Context.expm1 ratio else 0) p logRatio
  let far := zipWith (fun ratio difference =>
    if Algebraic.abs ratio < 1 then 0 else difference) logRatio (q - p)
  let difference := near + far
  let residual := castShape (reduce .sum difference [dim] false) (Shape.reduce_singleton _ _)
  let grad := difference - (q * Tensor.broadcast residual s _ (s.eraseIdx_broadcastDims dim))
  match reduction with
  | .mean => Tensor.map (Algebraic.divNat · (axisMeanDenominator s dim)) grad
  | .sum => grad

/--
Hinge loss (binary margin loss), `max(0, 1 - y x)` at every entry, averaged at
`reduction := .mean`, the default, and summed at `.sum`; the mean is

$\operatorname{hinge}(x,y)=\operatorname{mean}_i\max(0,1-y_i x_i)$.

Each term is IEEE 754-2019 `maximum (1 - x y, 0)` (`Context.maximum`), a NaN where the margin
`x y` is a NaN. At the kink, where the margin is one, the term is the constant zero, so dual
numbers get the tangent zero there, the subgradient that `hingeLossBackward` takes.

It is the usual SVM hinge loss. PyTorch's margin losses such as `HingeEmbeddingLoss` and
`MultiMarginLoss` behave similarly with different signatures.
-/
def Tensor.hingeLoss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : α :=
  let margin := predicted * target
  reduction.reduce (Tensor.map (fun m =>
    let v := (1 : α) - m
    if v == 0 then 0 else Context.maximum v 0
  ) margin)

/-- Subgradient of `hingeLoss predicted target reduction` with respect to `predicted`: `-y` times
the indicator of `1 - x y > 0`, divided once by `meanDenominator s` at `.mean`. The indicator is
zero at the kink, where the margin `x y` is one, and is a NaN at a NaN margin, so the gradient is a
NaN there. -/
def Tensor.hingeLossBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let margin := predicted * target
  let active := Tensor.map (fun m =>
    let v := (1 : α) - m
    if v > 0 then 1 else if v == v then 0 else v) margin
  reduction.spread (active * Tensor.neg target)

/-- The Poisson term `exp p - t * p` of a log-rate `p` and a count `t`. Where that value is not
finite, as where `exp p` or `t * p` overflows, the term is `d + d` for `d = exp p / 2 - t * (p / 2)`
with `exp p / 2` rounded once (`Context.expMul`) if that is finite, else `r * (r - t * p / r)` for
`r = exp (p / 2)` with the quotient rounded once (`Algebraic.mulDiv`) if that is finite
(`Context.orFinite`), and `exp p - t * p` if none is, which is NaN where `exp p` and `t * p`
overflow to the same infinity. The three forms agree over `ℝ`. The halved form keeps a
representable term whose parts are below twice the overflow threshold: at `p = 710` and
`t = 2 ^ 1015` in binary64 both `exp p` and `t * p` overflow, and the term is about `-2.589e307`.
The form in `r` reaches parts up to the square of that threshold, at an error of a few ulps of
`exp p`, since `r * r` doubles the rounding of `r`. Every form subtracts two parts of the size of
`exp p` and `t * p`, and a term below half an ulp of `exp p` is within the rounding of `exp p`
itself, so no evaluation that rounds `exp p` to the format keeps it: in binary64 at `p = 712` and
`t = 0x1.a6989ac23bad0p+1017` the term is `0` where it is about `9.2457e291`, a 35th of an ulp of
`exp p`, and in binary16 at `p = 13` and `t = 34016` it is `0` where it is about `205.4`. -/
def Loss.poissonTerm {α : Type} [Context α] (p t : α) : α :=
  Context.orFinite (MathFunctions.exp p - t * p) fun _ =>
    Context.orFinite
        (let d := Context.expMul p (Algebraic.divNat 1 2) - t * Algebraic.divNat p 2; d + d)
      fun _ =>
        let root := MathFunctions.exp (Algebraic.divNat p 2)
        root * (root - Algebraic.mulDiv t p root)

/-- The slope `exp p - t` of the Poisson term in its log-rate `p` at a count `t`. Where that value
is not finite, as where `exp p` overflows, the slope is `d + d` for `d = exp p / 2 - t / 2` with
`exp p / 2` rounded once (`Context.expMul`) if that is finite (`Context.orFinite`), and `exp p - t`
otherwise. The two forms agree over `ℝ`. A finite slope at a finite `t` has `exp p` below twice the
overflow threshold, so the halved form keeps it within an ulp of `exp p`: in binary16 at
`p = 355 / 32` and `t = 256`, `exp p` overflows and the slope, about `65502.88`, is `65472`; at the
binary64 `p` nearest `709.783` and `t = 2 ^ 1015` it is about `1.7947e308`. -/
def Loss.poissonSlope {α : Type} [Context α] (p t : α) : α :=
  Context.orFinite (MathFunctions.exp p - t) fun _ =>
    let d := Context.expMul p (Algebraic.divNat 1 2) - Algebraic.divNat t 2
    d + d

/-- The slope `exp p - t` of the Poisson term times `seed`, as `exp p * seed - t * seed` with the
first product rounded once (`Context.expMul`), which over `ℝ` is `(exp p - t) * seed`. It never
rounds `exp p` or the slope alone, so a product in range stays in range where the exponential
overflows, and a zero seed gives zero: in binary16 at `p = 24`, `t = 0` and seed `2 ^ -24` it is
`1579`. Where both products overflow it is not finite, though their difference can be. -/
def Loss.poissonSlopeSeeded {α : Type} [Context α] (p t seed : α) : α :=
  Context.expMul p seed - t * seed

/--
Poisson negative log-likelihood in log-input form, averaged over the entries at
`reduction := .mean`, the default, and summed at `.sum`. When `predicted` holds `log(rate)` and
`target` a nonnegative count, the loss of each entry, up to an additive constant that does not
affect gradients, is

$\operatorname{loss}_i=\exp(\mathtt{pred}_i)-\mathtt{target}_i\mathtt{pred}_i$.

Mathematically it is PyTorch's `PoissonNLLLoss(log_input=True, full=False)`. Each term is
`Loss.poissonTerm`, which keeps a representable term whose two parts overflow.
-/
def Tensor.poissonNLLLoss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : α :=
  reduction.reduce (Tensor.zipWith Loss.poissonTerm predicted target)

/-- Derivative of `poissonNLLLoss predicted target reduction` w.r.t. `predicted`: `exp p - t` at
each log-rate `p` and count `t` (`Loss.poissonSlope`), divided once by `meanDenominator s` at
`.mean`. -/
def Tensor.poissonNLLLossBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  reduction.spread (Tensor.zipWith Loss.poissonSlope predicted target)

/-- The pullback of `poissonNLLLoss predicted target reduction` to `predicted` at the cotangent
`seed` of each entry: `Tensor.seededPullback` of the gradient
`poissonNLLLossBackward predicted target reduction`, its entries `Loss.poissonSlopeSeeded` divided
once by `meanDenominator s` at `.mean`. Four binary16 entries at `p = 12` and `t = 0` give `40704`
at `.mean` and the seed one, where the slope `162755` overflows. The rule of `Op.poissonNLLLoss`
pulls a cotangent `g` back at the seed `g` at every entry, and its tangent sums the entries at the
seed of the tangent of `predicted`. -/
def Tensor.poissonNLLLossBackwardSeeded {s : Shape} (predicted target seed : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  seededPullback (poissonNLLLossBackward predicted target reduction) seed reduction.spread
    (zipWith3 Loss.poissonSlopeSeeded predicted target)

namespace Loss.Cosine

/-- The scale `max (maxAbs x) epsilon`, held constant under differentiation
(`Context.detach`), and the L2 norm of `x / scale` floored at `epsilon / scale`. A nonpositive
epsilon sets no floor and does not enter the scale, so a tensor with a nonzero entry is divided by
its largest magnitude before squaring. An all-zero tensor has the scale `epsilon` at a positive
epsilon, where its norm is the floor, and the scale zero otherwise, where in a binary format the
factors are `(0, NaN)` and the cosine is NaN: without a floor the cosine of a zero vector has no
value, as in PyTorch at `eps = 0`. For positive epsilon over the reals both factors are positive
and their product is the clipped L2 norm. Numerical callers divide by them separately. -/
def normFactors {s : Shape} (x : Tensor α s) (epsilon : α) : α × α :=
  let scale := Context.detach (max (Tensor.maxAbs x) epsilon)
  let squared := Tensor.map (fun value => let scaled := value / scale; scaled * scaled) x
  let norm := MathFunctions.sqrt (Tensor.sum squared)
  let cutoff := epsilon / scale
  (scale, if norm > cutoff then norm else cutoff)

/-- The cosine loss `1 - cos(predicted, target)` of two tensors read as one fiber each, the
value of `TorchLean.Tensor.cosineLoss` at a fiber.

Each tensor is divided by its own scale before squaring and then by its scaled norm
(`normFactors`), so no raw dot product or product of large norms is formed. Epsilon floors each
norm and is never added to it, and a nonpositive epsilon sets no floor. Pass a finite epsilon
representable in the scalar type.

When both norms are positive and above their floors, the normalized vectors `p̂` and `t̂` are unit
vectors over the reals, for every epsilon, and the loss is computed as `‖p̂ - t̂‖² / 2`, which
equals `1 - p̂ · t̂` there. Subtracting the rounded dot product from one would cancel for nearly
aligned vectors, whose loss is about `θ² / 2` at an angle `θ` while the rounding error of the dot
product is about the unit roundoff. At a zero norm or a norm at its floor the loss is
`1 - p̂ · t̂`, and over the reals the two branches agree
(`TorchLean.Loss.Cosine.fiberLoss_eq_one_sub_dot`). Nonfinite inputs and an overflowing scaled
reduction can produce nonfinite results. -/
def fiberLoss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (epsilon : α := Algebraic.defaultEpsilon) : α :=
  let (predScale, predNorm) := normFactors predicted epsilon
  let (targetScale, targetNorm) := normFactors target epsilon
  let normalizedPred := Tensor.map (fun value => (value / predScale) / predNorm) predicted
  let normalizedTarget := Tensor.map (fun value => (value / targetScale) / targetNorm) target
  if predNorm > 0 ∧ predNorm > epsilon / predScale ∧ targetNorm > 0 ∧
      targetNorm > epsilon / targetScale then
    let difference := normalizedPred - normalizedTarget
    Tensor.sum (difference * difference) / 2
  else
    (1 : α) - Tensor.sum (normalizedPred * normalizedTarget)

/--
Derivative of `fiberLoss` with respect to `predicted`.

If $\cos=(p\mathbin{\cdot}t)/(\lVert p\rVert\lVert t\rVert)$ and
$\operatorname{loss}=1-\cos$, then (for nonzero norms):

$$
\frac{\partial\operatorname{loss}}{\partial p}
=\frac{p\mathbin{\cdot}t}{\lVert p\rVert^3\lVert t\rVert}p
 -\frac{1}{\lVert p\rVert\lVert t\rVert}t.
$$

It is computed from the normalized vectors `p̂` and `t̂` of `fiberLoss` as a vector `d` less its
component along `p̂`, divided by the predicted norm, `(d - (p̂ · d) p̂) / ‖p‖`, and never forms the
fourth-degree denominator. Where both norms are positive and above their floors, `fiberLoss`
computes `‖p̂ - t̂‖² / 2` and `d = p̂ - t̂`, the derivative of that form. Elsewhere `fiberLoss`
computes `1 - p̂ · t̂` and `d = -t̂`. Over the reals `p̂` is a unit vector wherever the predicted
norm is above its floor, so both are `((p̂ · t̂) p̂ - t̂) / ‖p‖`, the gradient above
(`TorchLean.Loss.Cosine.fiberLossDeriv_eq_radial`). Equal inputs above both floors and a zero
target at a positive epsilon both give `d = 0`, so the derivative is zero exactly at both; at a
nonpositive epsilon a zero target is NaN after normalizing (`normFactors`), and so is the
derivative. When the predicted norm is at or below its floor, its clipped denominator is held
constant and the radial term `(p̂ · d) p̂` is zero. As in `fiberLoss`, a nonpositive epsilon sets no
floor. Pass a finite epsilon representable in the scalar type.
-/
def fiberLossDeriv {s : Shape}
  (predicted : Tensor α s) (target : Tensor α s) (epsilon : α := Algebraic.defaultEpsilon) :
    Tensor α s :=
  let (predScale, predNorm) := normFactors predicted epsilon
  let (targetScale, targetNorm) := normFactors target epsilon
  let normalizedPred := Tensor.map (fun value => (value / predScale) / predNorm) predicted
  let normalizedTarget := Tensor.map (fun value => (value / targetScale) / targetNorm) target
  let difference := zipWith (fun x t =>
    (if predNorm > 0 ∧ predNorm > epsilon / predScale ∧ targetNorm > 0 ∧
        targetNorm > epsilon / targetScale then x else 0) - t) normalizedPred normalizedTarget
  let along :=
    if predNorm > epsilon / predScale then Tensor.sum (normalizedPred * difference) else 0
  zipWith (fun x d => ((d - along * x) / predNorm) / predScale) normalizedPred difference

end Loss.Cosine

/-- Log-cosh loss: `log(cosh(predicted - target))` at every entry, averaged at
`reduction := .mean`, the default, and summed at `.sum`. -/
def Tensor.logCoshLoss {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : α :=
  let diff := predicted - target
  reduction.reduce (Tensor.map (fun d =>
    let a := Algebraic.abs d
    if a == d || a == -d then
      if a < 1 then
        -- cosh(a) = 1 + 2 sinh²(a/2), and log1p keeps the small loss near zero.
        let halfSinh := MathFunctions.sinh (a / 2)
        Context.log1p (2 * halfSinh * halfSinh)
      else
        -- Factoring out exp(a) avoids overflowing cosh(a) in the tails.
        a + Context.log1p (MathFunctions.exp (-(2 * a))) - MathFunctions.log 2
    else
      MathFunctions.log (MathFunctions.cosh d)) diff)

/-- Derivative of `logCoshLoss predicted target reduction` w.r.t. `predicted`: `tanh` of each
difference, divided once by `meanDenominator s` at `.mean`. -/
def Tensor.logCoshLossBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  reduction.spread (Tensor.map MathFunctions.tanh (predicted - target))

/--
Binary cross-entropy of one predicted probability against its target, with `predicted` clipped
into `[epsilon, 1 - epsilon]` so that no logarithm is taken at zero. It is the formula behind
PyTorch's `BCELoss`, which takes `predicted` as a probability:

$$
\operatorname{BCE}(p,y)
=-\left(y\log p+(1-y)\log(1-p)\right).
$$

Assumption: `target` is in `[0, 1]`. We do not clip the target. We only clip `predicted`.
The clipped `p` is below the upper clamp where `1 - p > epsilon`. For `epsilon ≥ 0` in a binary
floating-point format the test decides as over the reals at every finite clipped probability,
since `1 - p` is exact for `p` in `[1 / 2, 2]` and rounding cannot carry it across `epsilon`
elsewhere.
At the upper clamp the probability is `1 - epsilon` and its complement `epsilon`. Both logarithms
are taken without rounding `1 - epsilon`, as `log1p (-epsilon)` and `log epsilon`, since
`1 - epsilon` can round to one. Inside the interval, `log1p (-p)` retains the negative-class loss
when `1 - p` would round to one. Each logarithm is weighted by `Loss.weightedLog`, so a zero weight
`target` or `1 - target` drops its term even where the logarithm is infinite: at `epsilon = 0` the
loss is the unclipped one, `0` for a correct hard prediction and `+∞` for a positive weight on a
probability `0`. For `epsilon ≥ 1 / 2` the interval is empty and every `predicted` is read at the
upper clamp. A NaN `predicted` fails `predicted > epsilon` and is read as `epsilon`, so the term is
finite for a finite target and an `epsilon` in `(0, 1)`.
-/
def Loss.BinaryCrossEntropy.term (predicted : α) (target : α)
    (epsilon : α := Algebraic.defaultEpsilon) : α :=
  let p := if predicted > epsilon then predicted else epsilon
  let (logP, logComplement) :=
    if (1 : α) - p > epsilon then (MathFunctions.log p, Context.log1p (-p))
    else (Context.log1p (-epsilon), MathFunctions.log epsilon)
  let t := Loss.weightedLog target logP + Loss.weightedLog ((1 : α) - target) logComplement
  (0 : α) - t

/-- Selected derivative of `Loss.BinaryCrossEntropy.term` w.r.t. `predicted`, at a fixed target.

The clipped forward function is not differentiable at `epsilon` or `1 - epsilon`. This definition
tests the window as `Loss.BinaryCrossEntropy.term` does, `predicted > epsilon` and
`1 - predicted > epsilon`, and chooses zero at the two kinks, on the clipped exterior branches,
and for a NaN `predicted`, which fails both tests. The derivative in `target` is
`log (1 - q) - log q` at the clamped probability `q`; `Op.binaryCrossEntropy` freezes the target,
so it is not computed. -/
def Loss.BinaryCrossEntropy.termBackward (predicted : α) (target : α)
    (epsilon : α := Algebraic.defaultEpsilon) :
  α :=
  -- As in `Tensor.crossEntropyBackwardInput`, use the derivative of the selected clamp branch.
  if predicted > epsilon then
    if (1 : α) - predicted > epsilon then
      (predicted - target) / (predicted * ((1 : α) - predicted))
    else
      0
  else
    0

/-- `Loss.BinaryCrossEntropy.termBackward predicted target epsilon` times `seed`:
`(predicted - target) * seed / (predicted * (1 - predicted))` inside the window that `termBackward`
tests, and zero elsewhere. It is `Algebraic.mulDiv` of the three and never rounds the slope alone,
so it can be in range where the slope overflows: in binary16 at `predicted = 2 ^ -16`,
`target = 1` and seed `2 ^ -16` it is about `-1` and the slope about `-65536`. For
`epsilon ≥ 0` a zero seed gives zero at every finite target. -/
def Loss.BinaryCrossEntropy.termBackwardSeeded (predicted target seed : α)
    (epsilon : α := Algebraic.defaultEpsilon) : α :=
  if predicted > epsilon then
    if (1 : α) - predicted > epsilon then
      Algebraic.mulDiv (predicted - target) seed (predicted * ((1 : α) - predicted))
    else
      0
  else
    0

/-- Binary cross-entropy of probabilities against targets, `Loss.BinaryCrossEntropy.term` at
every entry, averaged at `reduction := .mean`, the default, and summed at `.sum`. -/
def Tensor.binaryCrossEntropy {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (epsilon : α := Algebraic.defaultEpsilon) (reduction : Loss.Reduction := .mean) : α :=
  reduction.reduce (zipWith (fun p y => Loss.BinaryCrossEntropy.term p y epsilon) predicted target)

/-- Derivative of `binaryCrossEntropy predicted target epsilon reduction` w.r.t. `predicted`:
`Loss.BinaryCrossEntropy.termBackward` at every entry, divided once by `meanDenominator s` at
`.mean`. -/
def Tensor.binaryCrossEntropyBackward {s : Shape} (predicted : Tensor α s) (target : Tensor α s)
    (epsilon : α := Algebraic.defaultEpsilon) (reduction : Loss.Reduction := .mean) : Tensor α s :=
  reduction.spread
    (zipWith (fun p y => Loss.BinaryCrossEntropy.termBackward p y epsilon) predicted target)

/-- The pullback of `binaryCrossEntropy predicted target epsilon reduction` to `predicted` at the
cotangent `seed` of each entry: `Tensor.seededPullback` of the gradient
`binaryCrossEntropyBackward predicted target epsilon reduction`, its entries
`Loss.BinaryCrossEntropy.termBackwardSeeded` divided once by `meanDenominator s` at `.mean`. The
rule of `Op.binaryCrossEntropy` pulls a cotangent `g` back at the seed `g` at every entry, and its
tangent sums the entries at the seed of the tangent of `predicted`. -/
def Tensor.binaryCrossEntropyBackwardSeeded {s : Shape} (predicted target seed : Tensor α s)
    (epsilon : α := Algebraic.defaultEpsilon) (reduction : Loss.Reduction := .mean) :
    Tensor α s :=
  seededPullback (binaryCrossEntropyBackward predicted target epsilon reduction) seed
    reduction.spread
    (zipWith3 (fun p y u => Loss.BinaryCrossEntropy.termBackwardSeeded p y u epsilon) predicted
      target)

/--
Binary cross-entropy of one logit `x` against its target `y`, the elementwise loss of PyTorch's
`BCEWithLogitsLoss` at `reduction='none'`:

$$
\ell(x,y)=y\operatorname{softplus}(-x)+(1-y)\operatorname{softplus}(x),
$$

which is `-(y log σ(x) + (1 - y) log (1 - σ(x)))` over ℝ. A term whose weight `y` or `1 - y` is
zero is dropped (`Loss.weightedLog`), so a correct infinite logit costs zero, `ℓ(+∞, 1) = ℓ(-∞, 0) =
0`, where the weighted sum would be `0 · ∞`, a NaN. A wrong infinite logit costs `+∞`, a soft
target gets the limit of the weighted sum, and a NaN logit or target gives a NaN.
-/
def Loss.BinaryCrossEntropyWithLogits.term (logit target : α) : α :=
  Loss.weightedLog target (Activation.softplus (-logit)) +
    Loss.weightedLog ((1 : α) - target) (Activation.softplus logit)

/-- Derivative of `Loss.BinaryCrossEntropyWithLogits.term` w.r.t. the logit,
`(1 - y) σ(x) - y σ(-x)`, which is `σ(x) - y` over ℝ. The two sigmoids keep the tail of a
confident logit: at `y = 1` it is `-σ(-x)`, where `σ(x) - 1` is zero once `σ(x)` rounds to one.
Near `σ(x) = y` the two products cancel: in binary64 at `x = 2^-60` and `y = 1/2` both are `1/4`
and the derivative is `0`, where `σ(x) - y` is about `2^-62`. -/
def Loss.BinaryCrossEntropyWithLogits.termBackward (logit target : α) : α :=
  ((1 : α) - target) * Context.sigmoid logit - target * Context.sigmoid (-logit)

/-- `Loss.BinaryCrossEntropyWithLogits.term` at each pair of entries of the logits and the target,
unreduced. -/
def Tensor.binaryCrossEntropyWithLogits {s : Shape} (logits target : Tensor α s) : Tensor α s :=
  zipWith Loss.BinaryCrossEntropyWithLogits.term logits target

/-- The pullbacks of `binaryCrossEntropyWithLogits` at the cotangent `g`: the logits receive `g`
times `Loss.BinaryCrossEntropyWithLogits.termBackward`, and the target `-(x g)`, since
`softplus (-x) - softplus x = -x`. The cotangent multiplies the rounded derivative, so a derivative
that underflows stays zero: in binary64 at `x = 750`, `y = 1` and `g = 2^1000` the logit pullback
is `0`, where `-g σ(-x)` is about `-2.04e-25`. At an infinite logit the target's pullback is
infinite at a nonzero `g` (`-∞` at `x = +∞`, `g = 1`) and a NaN at `g = 0`, as `ℓ(±∞, y)` is not
differentiable in `y`; the tangent (`binaryCrossEntropyWithLogitsJvp`) leaves out a zero target
direction there, which holds `y` fixed. -/
def Tensor.binaryCrossEntropyWithLogitsBackward {s : Shape} (logits target g : Tensor α s) :
    Tensor α s × Tensor α s :=
  (zipWith Loss.BinaryCrossEntropyWithLogits.termBackward logits target * g,
    Tensor.neg (logits * g))

/-- The tangent of `binaryCrossEntropyWithLogits` at the directions `dx` of the logits and `dy` of
the target: `Loss.BinaryCrossEntropyWithLogits.termBackward x y * dx` plus `-(x dy)`, except at an
infinite `x` (`Algebraic.isInf`) and a zero `dy` (`Algebraic.isZero`), where a fixed target adds
nothing: at `x = +∞`, `y = 1`, `dx = 1` and `dy = 0` the tangent is the logit term `0`, where
`-(x dy)` would be the NaN `-(∞ · 0)`. At a finite `x` the sum keeps the sign of a zero: `+0` at
`x = -1`, `y = 1` and `dx = dy = +0`, where the logit term is `-0`. -/
def Tensor.binaryCrossEntropyWithLogitsJvp {s : Shape} (logits target dx dy : Tensor α s) :
    Tensor α s :=
  zipWith3 (fun tangent logit direction =>
      if Algebraic.isInf logit && Algebraic.isZero direction then tangent
      else tangent + -(logit * direction))
    (binaryCrossEntropyWithLogitsBackward logits target dx).1 logits dy

end TorchLean

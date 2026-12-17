/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional
public import TorchLean.Tensor.Layers.Loss

/-!
# Loss

TorchLean loss helpers in the style of `torch.nn.functional`, which keep training loops close to
PyTorch:

```
loss = Loss.mse yhat y
loss = Loss.mse yhat y (reduction := .sum)
```

They use the shared operation interface, so the eager tape and the typed SSA/DAG recorder both run
them.

### PyTorch references

- `torch.nn.functional` (losses overview): https://pytorch.org/docs/stable/nn.functional.html
- `mse_loss`: https://pytorch.org/docs/stable/generated/torch.nn.functional.mse_loss.html
- `cross_entropy`: https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
- `nll_loss`: https://pytorch.org/docs/stable/generated/torch.nn.functional.nll_loss.html
- `binary_cross_entropy_with_logits`:
https://pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits.html
-/

@[expose] public section


open TorchLean.Shape (size size_append)

namespace TorchLean

open TorchLean.Tensor
open Ops
open nn

namespace Loss

/--
Reduce an elementwise loss tensor to a scalar according to `reduction`, the common final step of
losses like MSE and cross-entropy.
-/
def reduce {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (reduction : Reduction) :
    m (Ref (m := m) (α := α) Shape.scalar) := by
  cases reduction with
  | mean => exact functional.mean (m := m) (α := α) (s := s) x
  | sum => exact functional.sum (m := m) (α := α) (s := s) x

/--
Mean squared error between predictions and targets, as `torch.nn.functional.mse_loss`: the squared
difference at every coordinate, reduced by `reduction`. Without a weight it is the registered
operator `Op.mseLoss reduction`. A weight `w` multiplies the coordinate loss `l = (ŷ - y)²` at each
coordinate: `.sum` gives `Σ w l` and `.mean` the weighted mean `Σ w l / Σ w`.

The mean scales the weights by `c`, the largest `|w|`. A first run, cut from the tape by
`Op.detach`, forms `N = Σ Op.mulDiv l w c` and `D = Σ w / c`, which are `Σ w l / c` and `Σ w / c`
over `ℚ` and `ℝ` where `c` is nonzero, each term rounded once from the original factors, and the
mean is `N / D` where both are finite. In binary64 it is `2^-100` at the losses `[2^1000, 0]` and
the weights `[2^-100, 2^1000]`, where the share `2^-100 / 2^1000` underflows, and `2^-1074` at the
losses `[2^-1074, 2^-1074]` and the weights `[1, 1]`, where each term `2^-1074 / 2` of
`Σ (w / Σ w) l` rounds to zero. Where `N` or `D` overflows, both sums take each term times `k`,
`1 / n` rounded once for the `n` entries, so the mean is `1` at the losses `[1, 1]` and the
weights `[2^1023, 2^1023]`, where `Σ w` overflows, `9 · 2^1020` at the differences
`[3 · 2^510, 3 · 2^510]` and the weights `[1, 1]`, as `Op.mseLoss .mean` gives without a weight,
and `1` at sixteen unit losses and weights in the format of exponent width 3 and fraction width 8,
whose largest finite value is `15.96875`. In that format `k` is zero from `n = 2048` on, and the
mean of overflowing sums is a NaN there.

The value is that first run, and `Op.straightThrough` gives it the gradient and the tangent of
`Σ p (l - μ) / D` at the mean `μ`, with the shares `p = Op.mulDiv w 1 c`, or `k p` over `Σ k p`
where the sums overflow. Over `ℝ` that is the derivative of the mean, since `Σ p (l - μ)` is zero.
A loss receives `p g / D`, so a loss whose share underflows receives none, as in PyTorch's
`(l * w).sum() / w.sum()`: the loss at the weight `2^-100` above. A share receives
`(l - μ) g / D`, so the weight gradient at one coordinate is zero at every finite nonzero weight.
`c` stays on the tape: its cotangent is zero over `ℝ` and a rounding error of `Σ (l - μ) w`
otherwise, while a share's tangent at `w = c` is zero, where `dw / c` with `c` held constant
overflows, as at the one weight `2^-1074` along the direction `1`.

`D` cancels as `Σ w` does: at the weights `[3, -2, -1]` and the losses `[1, 0, 0]` it is zero and
the mean is `+∞`, where the shares `w / c` sum to `2^-54`, and at the weights `[1, -1 + 2^-52]` and
the losses `[2^980, 2^980]` the mean is `2^980`. A zero total weight gives the quotient `N / 0` in
the IEEE formats, `±∞` for a nonzero numerator and NaN for a zero one, as
`(l * w).sum() / w.sum()` does in PyTorch: `-∞` at the losses `[1, 4]` and the weights `[1, -1]`.
All-zero weights and an empty tensor give NaN there, and `0` over `ℚ` and `ℝ`, where division by
zero is zero. A zero weight removes a finite coordinate loss, while a NaN or infinite loss stays
NaN, because each loss is evaluated before the weight is applied.
-/
def mse {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape}
    (yhat y : Ref (m := m) (α := α) s)
    (reduction : Reduction := .mean) (weight : Option (Ref (m := m) (α := α) s) := none) :
    m (Ref (m := m) (α := α) Shape.scalar) :=
  match weight with
  | none => Ops.apply (m := m) (α := α) (.mseLoss (s := s) reduction) (yhat, y, ())
  | some weight => do
      let diff ← Ops.apply (m := m) (α := α) (.sub (s := s)) (yhat, y, ())
      let squared ← functional.square (m := m) (α := α) (s := s) diff
      match reduction with
      | .sum =>
          reduce (m := m) (α := α)
            (← Ops.apply (m := m) (α := α) (.mul (s := s)) (squared, weight, ())) .sum
      | .mean => do
          let spread (x : Ref (m := m) (α := α) Shape.scalar) :=
            Ops.apply (m := m) (α := α)
              (.broadcast (s := Shape.scalar) (t := s) (Shape.scalar_canBroadcastTo s).dims
                (Shape.scalar_canBroadcastTo s).broadcastDims) (x, ())
          let detach (x : Ref (m := m) (α := α) Shape.scalar) :=
            Ops.apply (m := m) (α := α) (.detach (s := Shape.scalar)) (x, ())
          let sum (x : Ref (m := m) (α := α) s) := reduce (m := m) (α := α) x .sum
          let one ← Ops.const (m := m) (α := α) (s := Shape.scalar) (Tensor.scalar 1)
          let largest ←
            if h : ∀ d ∈ List.finRange s.rank, 0 < s.extent d then do
              pure (Ref.cast (Shape.reduce_finRange s) (← Ops.apply (m := m) (α := α)
                (.reduce (s := s) .max (List.finRange _) false fun _ => h)
                (← Ops.apply (m := m) (α := α) (.abs (s := s)) (weight, ()), ())))
            else pure one
          let share ← Ops.apply (m := m) (α := α) (.mulDiv (s := s))
            (weight, ← spread one, ← spread largest, ())
          let terms ← Ops.apply (m := m) (α := α) (.mulDiv (s := s))
            (squared, weight, ← spread largest, ())
          let numer ← sum terms
          let denom ← Ops.apply (m := m) (α := α) (.div (s := Shape.scalar) .none)
            (← sum weight, largest, ())
          let probe ← detach (← Ops.apply (m := m) (α := α) (.add (s := Shape.scalar))
            (numer, denom, ()))
          let zero ← Ops.apply (m := m) (α := α) (.sub (s := Shape.scalar)) (probe, probe, ())
          let pick (x y : Ref (m := m) (α := α) Shape.scalar) := do
            functional.whereFinite (m := m) (α := α)
              (← Ops.apply (m := m) (α := α) (.add (s := Shape.scalar)) (x, zero, ())) y
          let count ← Ops.const (m := m) (α := α) (s := Shape.scalar)
            (Tensor.scalar (Algebraic.divNat 1 (meanDenominator s)))
          let scaled (x : Ref (m := m) (α := α) s) := do
            sum (← Ops.apply (m := m) (α := α) (.mul (s := s)) (← spread count, x, ()))
          let factor ← pick one count
          let numer ← detach (← pick numer (← scaled terms))
          let denom ← detach (← pick denom (← scaled share))
          let mean ← Ops.apply (m := m) (α := α) (.div (s := Shape.scalar) .none) (numer, denom, ())
          let surrogate ← Ops.apply (m := m) (α := α) (.mul (s := s))
            ((← Ops.apply (m := m) (α := α) (.mul (s := s)) (← spread factor, share, ())),
              ← Ops.apply (m := m) (α := α) (.sub (s := s)) (squared, ← spread mean, ()), ())
          Ops.apply (m := m) (α := α) (.straightThrough (s := Shape.scalar))
            ((← Ops.apply (m := m) (α := α) (.div (s := Shape.scalar) .none)
              (← sum surrogate, denom, ())), mean, ())

/--
Huber loss between predictions and targets, the two branches of `torch.nn.HuberLoss` (PyTorch 2.8)
with its defaults `delta = 1` and the mean: one application of `Op.huberLoss`, the mean or the sum
by `reduction` over all entries of the prediction tensor. For a positive `delta`, the elementwise
loss is `d² / 2` when `|d| ≤ delta` and `delta * (|d| - delta / 2)` otherwise, where
`d = prediction - target` (`Loss.Huber.term`).

The target receives zero gradient, because `Op.huberLoss` freezes its target port as `Op.l1Loss`,
`Op.hingeLoss` and `Op.logCoshLoss` do, while `F.huber_loss` differentiates both inputs. Outside
`[-delta, delta]` the derivative has magnitude `delta`. Huber loss is `delta` times Smooth L1 loss
with `beta = delta`, so the two agree only for `delta = 1`.

`checkDQNHuber` in `TorchLeanTest/CUDA/Trainer.lean` runs it on the CUDA tape in binary32 and
binary64, both reductions, and compares the bits of the loss and the gradient with
`Tensor.huberLoss` and `Tensor.huberLossBackward`. That reference is ours, and no test runs PyTorch
on this loss.
-/
def huber {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    {s : Shape}
    (prediction target : Ref (m := m) (α := α) s)
    (delta : α := 1) (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) :=
  Ops.apply (m := m) (α := α) (.huberLoss reduction)
    (prediction, .ref target,
      .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar delta)), ())

/--
The hinge loss `max(0, margin - z y)` of scores `z` and labels `y ∈ {-1, 1}` at every entry,
reduced by `reduction` (default the mean). The default `margin := 1` is the soft-margin SVM loss,
whose mean is `Tensor.hingeLoss z y`, and `margin := 0` is the perceptron criterion `max(0, -z y)`
(Bishop, eq. 4.54). It is composed from `Op.mul`, `Op.sub` and `Op.relu`, so the label receives the
gradient `-z` where the margin is violated, as `Op.mul` differentiates both inputs, while the
registered `Op.hingeLoss` freezes its target. PyTorch analogue: `torch.relu(margin - y * z).mean()`.
-/
def hinge {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (scores labels : Ref (m := m) (α := α) s) (margin : α := 1)
    (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let product ← Ops.apply (m := m) (α := α) (.mul (s := s)) (scores, labels, ())
  let level ← functional.full (m := m) (α := α) s margin
  let slack ← Ops.apply (m := m) (α := α) (.sub (s := s)) (level, product, ())
  reduce (m := m) (α := α) (← Ops.apply (m := m) (α := α) (.relu (s := s)) (slack, ())) reduction

/-- Cross-entropy from a fixed teacher's logits along `dim`.

The loss keeps the teacher's logit differences available for a cancellation-resistant student
gradient, so the teacher's predictions need no rounding to probabilities first. The teacher is
detached in both forward and reverse mode. The loss is the plain sum at `.sum`, and `.mean`
divides that sum by the number of class slices. Eager CPU, LibTorch CUDA and typed graphs
implement this loss, which has no canonical IR export.
-/
def distill {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (dim : Nat) [Shape.AxisInBounds dim s]
    (student teacher : Ref (m := m) (α := α) s) (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let teacher ← Ops.apply .detach (teacher, ())
  Ops.apply (.distillLoss ⟨dim, Shape.AxisInBounds.proof⟩ reduction) (student, teacher, ())

/--
The shape of a loss over terms of shape `s` at `reduction`: `s` itself with no reduction (`none`,
PyTorch's `reduction="none"`), the scalar at the sum or the mean.
-/
abbrev reducedShape (s : Shape) : Option Reduction → Shape
  | none => s
  | some _ => Shape.scalar

/--
Indexed negative log-likelihood along an arbitrary class axis, as `torch.nn.functional.nll_loss`.

The shape contract is:

* `logProbs` has shape `prefix ++ [classes] ++ suffix`,
* `dim = rank prefix` identifies the `classes` dimension,
* `target` has shape `prefix ++ suffix` and element type `Fin classes`, and
* each term is `-logProbs[..., target[...], ...]` at a coordinate of `prefix ++ suffix`, the
  shape with the class axis removed, which keeps every suffix coordinate aligned with its label.

With `reduction := none` the result is the tensor of the terms, of shape `prefix ++ suffix`; with
`some r` it is their sum or mean, a scalar (`reducedShape`). Invalid class labels are
unrepresentable.
-/
def nll {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leading trailing : Shape} {classes : Nat}
    (dim : Nat) (_hDim : dim = leading.rank)
    (logProbs : Ref (m := m) (α := α) (leading ++ (Shape.dim classes trailing)))
    (target : Ops.DataRef (m := m) (α := α) (Fin classes)
      (leading ++ trailing))
    (reduction : Option Reduction := some .mean) :
    m (Ref (m := m) (α := α) (reducedShape (leading ++ trailing) reduction)) := do
  let toIndices := fun (target : Tensor (Fin classes) (leading ++ trailing)) =>
    (Tensor.ofFn fun i =>
      let targetClass := target.getFlat i
      let inner := Shape.size trailing
      let outer := i.val / inner
      let flatIndex := outer * (classes * inner) + targetClass.val * inner + i.val % inner
      ⟨flatIndex, by
        have hInner : 0 < inner := by
          by_contra h
          have hZero : Shape.size trailing = 0 := by
            simpa [inner] using Nat.eq_zero_of_not_pos h
          simpa [Shape.size_append, hZero] using i.isLt
        have hOuter : outer < Shape.size leading := by
          apply Nat.div_lt_of_lt_mul
          simpa [Shape.size_append, Nat.mul_comm] using i.isLt
        have hRemainder : i.val % inner < inner := Nat.mod_lt _ hInner
        have hClassInner : targetClass.val * inner + i.val % inner < classes * inner := by
          calc
            targetClass.val * inner + i.val % inner < targetClass.val * inner + inner :=
              Nat.add_lt_add_left hRemainder _
            _ = (targetClass.val + 1) * inner := by simp [Nat.add_mul]
            _ ≤ classes * inner :=
              Nat.mul_le_mul_right inner (Nat.succ_le_iff.mpr targetClass.isLt)
        calc
          flatIndex < outer * (classes * inner) + classes * inner := by
            simpa [flatIndex, Nat.add_assoc] using
              Nat.add_lt_add_left hClassInner (outer * (classes * inner))
          _ = (outer + 1) * (classes * inner) := by simp [Nat.add_mul]
          _ ≤ Shape.size leading * (classes * inner) :=
            Nat.mul_le_mul_right _ (Nat.succ_le_iff.mpr hOuter)
          _ = Shape.size (leading ++ (Shape.dim classes trailing)) := by
            simp [inner, Shape.size_append]⟩ :
      Tensor (Fin (Shape.size (leading ++ (Shape.dim classes trailing))))
        [Shape.size (leading ++ trailing)])
  let flat ← Ops.apply (m := m) (α := α)
      (.reshape (s := leading ++ (Shape.dim classes trailing))
        (t := [Shape.size (leading ++ (Shape.dim classes trailing))]) (by simp))
      (logProbs, ())
  -- The flattened log-probabilities at the flattened targets: a gather along axis 0.
  let flatTarget := Ops.mapData (m := m) (α := α)
    (fun x => Tensor.map (fun tuple => tuple ⟨0, Nat.one_pos⟩)
      (Tensor.selectIndices (s := [Shape.size (leading ++ (Shape.dim classes trailing))])
        ⟨0, Shape.AxisInBounds.proof⟩ (toIndices x))) target
  let picked : Ref (m := m) (α := α) [Shape.size (leading ++ trailing)] ←
    Ref.cast (m := m) (α := α)
        (by rw [Shape.eraseAxes_selectBatch, List.append_nil]; rfl) <$>
      Ops.apply (m := m) (α := α)
        (.gather
          (Shape.selectDims [Shape.size (leading ++ (Shape.dim classes trailing))]
            ⟨0, Shape.AxisInBounds.proof⟩)
          (Shape.selectBatch [Shape.size (leading ++ (Shape.dim classes trailing))]
            ⟨0, Shape.AxisInBounds.proof⟩ (Shape.size (leading ++ trailing)))
          (.select [Shape.size (leading ++ (Shape.dim classes trailing))]
            ⟨0, Shape.AxisInBounds.proof⟩ (Shape.size (leading ++ trailing))))
        (flat, flatTarget, ())
  let losses ← Ops.apply (m := m) (α := α) (.scale (s := [Shape.size (leading ++ trailing)]))
      (picked, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1))), ())
  let losses ← Ops.apply (m := m) (α := α)
      (.reshape (s := [Shape.size (leading ++ trailing)]) (t := leading ++ trailing)
        (by simp)) (losses, ())
  (match reduction with
    | none => pure losses
    | some reduction => reduce (m := m) (α := α) losses reduction :
    m (Ref (m := m) (α := α) (reducedShape (leading ++ trailing) reduction)))

/--
The target of a cross-entropy along the class axis `dim` of logits of shape `s`, in one of the two
representations of `torch.nn.functional.cross_entropy`:

* `labels`: a class index at every coordinate of the class-erased shape `prefix ++ suffix`, data of
  element type `Fin classes`, for logits of shape `prefix ++ [classes] ++ suffix` and `dim = rank
  prefix`; a label receives no gradient, and an invalid class is unrepresentable.
* `weights`: a weight per class at every coordinate, a reference of the logits' shape, such as
  one-hot rows or class probabilities; the weights receive their gradient, minus the
  log-probabilities.
-/
inductive ClassTarget {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] : (s : Shape) → (dim : Nat) → Type where
  /-- Class indices of the class-erased shape, the class axis after `leading`. -/
  | labels {leading trailing : Shape} {classes : Nat}
      (labels : Ops.DataRef (m := m) (α := α) (Fin classes) (leading ++ trailing)) :
      ClassTarget (leading ++ Shape.dim classes trailing) leading.rank
  /-- Class weights of the logits' shape along the axis `dim`. -/
  | weights {s : Shape} {dim : Nat} [bounds : Shape.AxisInBounds dim s]
      (weights : Ref (m := m) (α := α) s) : ClassTarget s dim

/--
Cross-entropy of logits along the class axis `dim` against `target`, reduced by `reduction` (the
mean by default), as `torch.nn.functional.cross_entropy`.

* Labels (`ClassTarget.labels`): `Op.logSoftmax` along `dim`, then `nll`, the mean over the
  coordinates of the class-erased shape. The labels stay indices, with no target of the classes'
  width at each coordinate, so the log-probabilities are those of `Op.logSoftmax`, normalized in
  one level (`LogSoftmax.vec`). Where every exponential `exp (x j - x p)` of a fiber's tail, `p`
  its largest logit, rounds to zero, the term at the label `p` and its gradient are zero: at the
  binary64 logits `[0, -746, -746, -746, -746]` and the label `0` both are `0`, where
  `log (1 + 4 exp (-746))` rounds to `2^-1074` and the weights form gives that term and the
  gradient `-2^-1074`. The exact term there is at most about `(n - 1) u` for `n` classes and `u`
  half the least subnormal: `2^-1075` in binary64, but `2^-25` in binary16, so up to about `9e-4`
  over 30522 classes.
* Weights (`ClassTarget.weights`): the registered operator `Op.crossEntropy`, `-Σ w log_softmax`
  along `dim`, the mean over the class slices, with the two-level normalizer
  (`LogSoftmax.twoLevelVec`). The eager and typed-graph backends keep the original logits inside
  the loss, so a zero weight need not multiply an overflowing log-probability, and the weights
  keep their gradients. The weights are not normalized.
-/
def crossEntropy {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (dim : Nat) (logits : Ref (m := m) (α := α) s)
    (target : ClassTarget (m := m) (α := α) s dim) (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) :=
  match target, logits with
  | .labels (leading := leading) (trailing := trailing) (classes := classes) labels, logits =>
      letI : Shape.AxisInBounds leading.rank (leading ++ (Shape.dim classes trailing)) :=
        ⟨by simp [Shape.rank_concat]⟩
      do
      let logp ← Ops.apply (m := m) (α := α)
          (.logSoftmax (s := leading ++ (Shape.dim classes trailing))
            ⟨leading.rank, Shape.AxisInBounds.proof⟩) (logits, ())
      nll (m := m) (α := α) leading.rank rfl logp labels (reduction := some reduction)
  | .weights (s := s) (dim := dim) (bounds := bounds) weights, logits =>
      Ops.apply (m := m) (α := α)
        (.crossEntropy (s := s) ⟨dim, bounds.proof⟩ reduction .logits) (logits, weights, ())

/--
The target probability of class `k` for a sample of class `label` under label smoothing `ε`, in
binary64. By default the uniform form of Szegedy et al. ("Rethinking the Inception Architecture
for Computer Vision", CVPR 2016, Sec. 7), `(1 - ε) * δ + ε / classes` with `δ` the one-hot entry,
which `ε = 0` leaves the one-hot target exactly; `crossEntropy` against these weights
(`ClassTarget.weights`) is the loss of `torch.nn.functional.cross_entropy(logits, label,
label_smoothing=ε)`. With `spreadOverOthers` the target is `1 - ε` at the label and
`ε / (classes - 1)` at every other class, the form of the `LabelSmoothingCrossEntropyLoss` of the
ViT-CIFAR recipe (omihub777/ViT-CIFAR, `criterions.py`).
-/
def smoothedTarget (classes : Nat) (smoothing : Float) (label k : Nat)
    (spreadOverOthers : Bool := false) : Float :=
  if spreadOverOthers then
    if k == label then 1 - smoothing else smoothing / (classes - 1).toFloat
  else
    (1 - smoothing) * (if k == label then 1 else 0) + smoothing / classes.toFloat

/--
Binary cross-entropy with logits, `torch.nn.functional.binary_cross_entropy_with_logits`: the
elementwise `Op.binaryCrossEntropyWithLogits`, `y * softplus(-x) + (1-y) * softplus(x)` with a
term of zero weight dropped, then `reduction`. A correct infinite logit costs zero, at `x = +∞,
y = 1` and at `x = -∞, y = 0`, where the weighted sum would be the NaN `0 · ∞`. A wrong infinite
logit costs `+∞`, and a NaN logit or target gives a NaN.

The logits receive `g ((1 - y) σ(x) - y σ(-x))`, so the tail `σ(-x)` of a confident correct logit
survives where `σ(x) - y` would round to zero, and the target receives `-(x g)`.
Targets are expected in `[0,1]` (typically 0/1), same shape as `logits`.
-/
def binaryCrossEntropyWithLogits {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape}
    (logits target : Ref (m := m) (α := α) s)
    (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let losses ← Ops.apply (m := m) (α := α) (.binaryCrossEntropyWithLogits (s := s))
    (logits, target, ())
  Loss.reduce (m := m) (α := α) (s := s) losses reduction

end Loss

end TorchLean

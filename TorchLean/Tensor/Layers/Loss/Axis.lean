/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Reduce.Fibers
public import TorchLean.Tensor.Layers.Loss

/-!
# Cross-entropy and cosine loss along any axes

`crossEntropy input x target dim` is the cross-entropy with classes along `dim`, at any positive
rank, and `input` says what `x` holds. With `.probabilities epsilon` the probabilities are clamped
into `[epsilon, 1 - epsilon]` before the logarithm: a probability `p` is below the upper clamp
where `1 - p > epsilon`, the logarithm at the upper clamp is `log1p (-epsilon)`, so no rounded
`1 - epsilon` enters the loss, and a zero target weight drops its term (`Loss.weightedLog`). With
`.logits` the log-probabilities of each fiber come from `LogSoftmax.twoLevelVec`, and a weighted
term whose log-probability is not finite is rebuilt from the shifted normalizer and a rescaled
logit difference. Both sum the weighted log-probabilities in one flat row-major fold over the
whole tensor and divide by the number of fibers along `dim` at `reduction := .mean`, the default.

The `.logits` case is `torch.nn.CrossEntropyLoss` (PyTorch 2.8 docs) with class-probability
targets, `l_n = -Σ_c y_{n,c} log softmax(x_n)_c` averaged as `Σ_n l_n / N`, at torch's defaults
`weight=None` and `label_smoothing=0.0`, coded by hand. Targets are probabilities or other
weights, never class indices. By default the log-probabilities come from `LogSoftmax.vec`, which
shifts the largest logit to an exact zero and takes `log1p` of the other exponentials. When
another class exists, neither the largest logit nor the runner-up is infinite, that computed sum
of exponentials is zero, and the computed exponential of the log-sum-exp of the other classes and
every entry of the two-level result are finite (`LogSoftmax.isTwoLevelCandidate`), they come from
the two-level normalizer of Barron, Gnanapragasam and Tschannen, "A Fix for Softmax and
Cross-Entropy" (2026, arXiv:2610.31642): a softplus of the log-sum-exp of the other classes, whose
inner sum is shifted by the runner-up logit. Over ℝ both are eq. (5) of that paper.
`CrossEntropyLoss` expects unnormalized logits, so the `.probabilities` case has no counterpart
there.

`cosineLoss x y dims keepdim epsilon` is the loss `1 - cos` of the fibers of `x` and `y` over
`dims`, computed from scaled norms by `TorchLean.Loss.Cosine.fiberLoss`. `cosineLoss_apply` states
that an entry is the loss of its fibers, and `cosineLoss_finRange` that the loss over every axis is
the loss of the two whole tensors. Its gradient `cosineLossBackward` and its derivative
`cosineLossJvp` take `Loss.Cosine.fiberLossDeriv`, the closed-form gradient of the fiber loss, of
each pair of fibers once (`TorchLean.Tensor.ofFibers`); `cosineLossBackward_apply` and
`cosineLossJvp_apply` express an entry through the fibers of its output coordinate, and the
`_finRange` lemmas express both over every axis through `fiberLossDeriv` of the two whole tensors.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-- The fiber of `x` over every axis is `x` with its shape spelled as the selected shape. -/
theorem ofFn_reduceSource_finRange (x : Tensor α s) (keepdim : Bool)
    (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    (Tensor.ofCoordFn fun r => x (s.reduceSource (List.finRange s.rank) keepdim o r) :
      Tensor α (s.selectAxes (List.finRange s.rank))) =
      castShape x s.selectAxes_finRange.symm := by
  refine eq_castShape_of_index _ fun c c' hcc => ?_
  rw [Tensor.get_ofCoordFn]
  congr 1
  apply Shape.Coord.ext_index
  intro k hk
  rw [Shape.index_reduceSource, dite_eq_left hk, ite_eq_left (List.mem_finRange _),
    Shape.sortedAxes_finRange, List.idxOf_finRange]
  exact (hcc k).symm

variable [Context α]

/-! ## Cross-entropy -/

end TorchLean.Tensor

namespace TorchLean.Loss.CrossEntropy
variable {α : Type} [Storage α] {s : Shape}
variable [Context α]

/-- What `crossEntropy` receives along the class axis. -/
inductive InputKind (α : Type)
  /-- Probabilities, clamped into `[epsilon, 1 - epsilon]` before the logarithm, with a NaN read
  as `epsilon` (`Loss.CrossEntropy.logClamped`). A probability `p` is below the upper clamp where
  `1 - p > epsilon`, and the logarithm at the upper clamp is `log1p (-epsilon)`, so `1 - epsilon`
  is never rounded. Each logarithm is weighted by its target through `Loss.weightedLog`, so a zero
  weight contributes `0` at every `epsilon`: at `epsilon = 0` the loss is unclipped, `0` for a
  correct one-hot prediction and `+∞` for a positive weight on a probability `0`. For
  `epsilon ≥ 1 / 2` the interval is empty and every probability is read at the upper clamp. -/
  | probabilities (epsilon : α)
  /-- Logits, normalized by log-softmax. -/
  | logits

/-- The logarithm of the probability `v` clamped into `[epsilon, 1 - epsilon]`, a NaN read as
`epsilon`: what the probabilities cross-entropy weights by its target. The clamped `p` is below the
upper clamp where `1 - p > epsilon`, and `p = 1 - epsilon` is at the clamp. The logarithm at the
clamp is `log1p (-epsilon)`, so `1 - epsilon` is never rounded. For `epsilon ≥ 0` in a binary
floating-point format the test decides as over the reals at every finite clamped probability,
since `1 - p` is exact for `p` in `[1 / 2, 2]` and rounding cannot carry it across `epsilon`
elsewhere. -/
def logClamped (epsilon v : α) : α :=
  let v := if v > epsilon then v else epsilon
  if (1 : α) - v > epsilon then MathFunctions.log v else Context.log1p (-epsilon)

end TorchLean.Loss.CrossEntropy

namespace TorchLean.Tensor
variable {α : Type} [Storage α] {s : Shape}
variable [Context α]

/-- Cross-entropy of `x` against `target` with classes along `dim`: minus the flat row-major sum of
the target-weighted log-probabilities, divided by the number of fibers along `dim` at `.mean`. The
sum is taken before the division, so the mean overflows where the sum does: in binary16, two rows
`[1/4, 3/4]` against the target `[32768, -32768]` give `+∞` where the mean is about `35999.3`. -/
def crossEntropy (input : Loss.CrossEntropy.InputKind α) (x target : Tensor α s) (dim : Fin s.rank)
    (reduction : Loss.Reduction := .mean) : α :=
  match input with
  | .probabilities epsilon =>
      let total := Tensor.sum
        (zipWith Loss.weightedLog target (map (Loss.CrossEntropy.logClamped epsilon) x))
      match reduction with
      | .mean => meanOverAxisSlices (s := s) dim (-total)
      | .sum => -total
  | .logits =>
      let total := Tensor.sum (Loss.CrossEntropy.terms dim x target)
      match reduction with
      | .mean => meanOverAxisSlices (s := s) dim (-total)
      | .sum => -total

/-- The gradient of `crossEntropy input x target dim reduction` with respect to `x` at a fixed
target, divided by the number of fibers along `dim` at `.mean`. For probabilities it is
`-target / x` strictly inside the clamp window, where `x > epsilon` and `1 - x > epsilon` as in
`Loss.CrossEntropy.logClamped`, and zero elsewhere, including at the two clamp kinks. For logits it
is the log-softmax VJP of `-target` at the log-probabilities `logSoftmax x dim .twoLevel` of the
loss, so each class fiber contributes `softmax x * sum target - target`, the gradient of the loss
for weighted, unnormalized and zero targets alike. -/
def crossEntropyBackwardInput (input : Loss.CrossEntropy.InputKind α)
    (x target : Tensor α s) (dim : Fin s.rank)
    (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let grad := match input with
    | .probabilities epsilon => zipWith (fun q p =>
        if q > epsilon then
          if (1 : α) - q > epsilon then -p / q else 0
        else
          0) x target
    | .logits => logSoftmaxBackward (logSoftmax x dim .twoLevel)
        (map (fun x => -x) target) dim
  match reduction with
  | .mean => map (Algebraic.divNat · (axisMeanDenominator s dim)) grad
  | .sum => grad

/-- The pullback of `crossEntropy (.probabilities epsilon) x target dim reduction` to `x` at the
cotangent `seed` of each entry: `seededPullback` of the gradient
`crossEntropyBackwardInput (.probabilities epsilon) x target dim reduction`, its entries
`-(Algebraic.mulDiv target seed x)` strictly inside the clamp window, tested as
`crossEntropyBackwardInput` tests it, and zero elsewhere, divided by the number of fibers along
`dim` at `.mean`. The entries never round the gradient `target / x` alone, so they can be in range
where that gradient overflows: in binary16 at `x = 2 ^ -16`, `target = 1` and seed `2 ^ -16` the
entry is `-1`, where the gradient is `-65536`. The rule of `Op.crossEntropy` of probabilities pulls
a cotangent `g` back at the seed `g` at every entry, and its tangent sums the entries at the seed of
the tangent of `x`. -/
def crossEntropyBackwardInputSeeded (epsilon : α) (x target seed : Tensor α s)
    (dim : Fin s.rank) (reduction : Loss.Reduction := .mean) : Tensor α s :=
  seededPullback (crossEntropyBackwardInput (.probabilities epsilon) x target dim reduction) seed
    (match reduction with
      | .mean => map (Algebraic.divNat · (axisMeanDenominator s dim))
      | .sum => id)
    (zipWith3 (fun q p u =>
      if q > epsilon then
        if (1 : α) - q > epsilon then -Algebraic.mulDiv p u q else 0
      else
        0) x target)

/-- The gradient of `crossEntropy input x target dim reduction` with respect to `target`,
multiplied by the upstream scalar `seed`: minus the log-probabilities of `x` along `dim` at weight
`seed`, divided by the number of fibers at `.mean`, which does not read the target, since the loss
is linear in it. For probabilities they are the logarithms of the clamped probabilities
(`Loss.CrossEntropy.logClamped`), for logits the log-softmax of `x`. The terms are computed with
weight `seed` as the loss computes them with the target's weights, through `Loss.weightedLog` and,
for logits, the same reconstruction, so a zero or small seed never multiplies an infinite or
overflowed log-probability. At `.mean` a weighted term is divided by the number of fibers
afterwards, so it overflows where its quotient is finite: in binary16, probability `2 ^ -10` at the
seed `2 ^ 15` over 8 fibers gives `+∞` where the entry is about `28390`. Weighting by the seed
divided by that number first would lose a true infinity, since a weight that rounds to zero drops
the logarithm of a zero probability. -/
def crossEntropyBackwardTarget (input : Loss.CrossEntropy.InputKind α) (x : Tensor α s)
    (dim : Fin s.rank) (seed : α := 1) (reduction : Loss.Reduction := .mean) : Tensor α s :=
  let terms := match input with
    | .probabilities epsilon =>
        zipWith Loss.weightedLog (full s seed) (map (Loss.CrossEntropy.logClamped epsilon) x)
    | .logits => Loss.CrossEntropy.terms dim x (full s seed)
  match reduction with
  | .mean => map (fun value => Algebraic.divNat (-value) (axisMeanDenominator s dim)) terms
  | .sum => neg terms

/-! ## Cosine loss -/

/-- Cosine loss of `x` and `y` over the axes `dims`: `Loss.Cosine.fiberLoss` of the fibers
through each output coordinate, read in row-major order of `x`. -/
def cosineLoss (x y : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (epsilon : α := Algebraic.defaultEpsilon) : Tensor α (s.reduce dims keepdim) :=
  Tensor.ofCoordFn fun o =>
    Loss.Cosine.fiberLoss (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
      (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon

/-- An entry of `cosineLoss x y dims keepdim epsilon` is the cosine loss of the fibers through
it. -/
theorem cosineLoss_apply (x y : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (epsilon : α) (o : (s.reduce dims keepdim).Coord) :
    cosineLoss x y dims keepdim epsilon o =
      Loss.Cosine.fiberLoss (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
        (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon :=
  Tensor.get_ofCoordFn _ o

end TorchLean.Tensor

namespace TorchLean.Loss.Cosine
open TorchLean.Tensor
variable {α : Type} [Storage α] {s : Shape}
variable [Context α]

/-- The cosine loss of two tensors does not depend on how their equal shape is spelled. -/
theorem fiberLoss_castShape {t u : Shape}
    (h : t = u) (x y : Tensor α t)
    (epsilon : α) :
    Loss.Cosine.fiberLoss (castShape x h) (castShape y h) epsilon =
      Loss.Cosine.fiberLoss x y epsilon := by
  subst h
  rfl

/-- The derivative of the cosine loss of two tensors commutes with spelling their equal shape
another way. -/
theorem fiberLossDeriv_castShape {t u : Shape} (h : t = u) (x y : Tensor α t) (epsilon : α) :
    Loss.Cosine.fiberLossDeriv (castShape x h) (castShape y h) epsilon =
      castShape (Loss.Cosine.fiberLossDeriv x y epsilon) h := by
  subst h
  rfl

end TorchLean.Loss.Cosine

namespace TorchLean.Tensor
variable {α : Type} [Storage α] {s : Shape}
variable [Context α]

/-- The cosine loss over every axis, read at its one output coordinate, is the loss of the two
whole tensors. -/
theorem cosineLoss_finRange (x y : Tensor α s) (keepdim : Bool) (epsilon : α)
    (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    cosineLoss x y (List.finRange s.rank) keepdim epsilon o =
      Loss.Cosine.fiberLoss x y epsilon := by
  rw [cosineLoss_apply, ofFn_reduceSource_finRange, ofFn_reduceSource_finRange,
    Loss.Cosine.fiberLoss_castShape]

/-- The gradient of `cosineLoss x y dims keepdim epsilon` with respect to `x` at the upstream
gradient `g`: on the fiber through each output coordinate `o`, `Loss.Cosine.fiberLossDeriv` of the
two fibers through `o` scaled by `g o`, computed once per fiber (`ofFibers`). The derivative is
about `1 / ‖x‖` and is rounded before the scaling, so it can overflow where the scaled entry is
finite: binary16 fibers `x = [2^-24, 0]` and `y = [0, 1]` at epsilon `0` and `g = 2^-10` give `-∞`
where the entry is `-2^14`. -/
def cosineLossBackward (x y : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (epsilon : α) (g : Tensor α (s.reduce dims keepdim)) : Tensor α s :=
  ofFibers dims keepdim fun o =>
    Tensor.scale (Loss.Cosine.fiberLossDeriv
      (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
      (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon) (g o)

/-- The derivative of `cosineLoss x y dims keepdim epsilon` in `x` along `dx`: at each output
coordinate `o`, the dot product of `Loss.Cosine.fiberLossDeriv` of the two fibers through `o` with
the fiber of `dx` through `o`. The derivative overflows before the product as in
`cosineLossBackward`. -/
def cosineLossJvp (x y dx : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (epsilon : α) : Tensor α (s.reduce dims keepdim) :=
  Tensor.ofCoordFn fun o =>
    Tensor.dot (Loss.Cosine.fiberLossDeriv
      (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
      (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon)
      (Tensor.ofCoordFn fun r => dx (s.reduceSource dims keepdim o r))

/-- The fiber of `cosineLossBackward x y dims keepdim epsilon g` through `o` is
`Loss.Cosine.fiberLossDeriv` of the two fibers through `o`, the closed-form gradient of their loss,
scaled by `g o`. -/
theorem cosineLossBackward_reduceSource (x y : Tensor α s) (dims : List (Fin s.rank))
    (keepdim : Bool) (epsilon : α) (g : Tensor α (s.reduce dims keepdim))
    (o : (s.reduce dims keepdim).Coord) (r : (s.selectAxes dims).Coord) :
    cosineLossBackward x y dims keepdim epsilon g (s.reduceSource dims keepdim o r) =
      Tensor.scale (Loss.Cosine.fiberLossDeriv
        (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
        (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon) (g o) r :=
  ofFibers_reduceSource _ o r

/-- An entry of `cosineLossBackward x y dims keepdim epsilon g` at `c` is the entry, at the indices
of `c` along `dims`, of `Loss.Cosine.fiberLossDeriv` of the fibers through the output coordinate of
`c`, scaled by `g` there. -/
theorem cosineLossBackward_apply (x y : Tensor α s) (dims : List (Fin s.rank))
    (keepdim : Bool) (epsilon : α) (g : Tensor α (s.reduce dims keepdim)) (c : s.Coord) :
    cosineLossBackward x y dims keepdim epsilon g c =
      Tensor.scale (Loss.Cosine.fiberLossDeriv
        (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim
          (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) r))
        (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim
          (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) r))
        epsilon)
        (g (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c))
        (listedCoord dims c) :=
  ofFibers_apply _ c

/-- An entry of `cosineLossJvp x y dx dims keepdim epsilon` is the dot product of
`Loss.Cosine.fiberLossDeriv` of the fibers through it with the fiber of `dx` through it. -/
theorem cosineLossJvp_apply (x y dx : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (epsilon : α) (o : (s.reduce dims keepdim).Coord) :
    cosineLossJvp x y dx dims keepdim epsilon o =
      Tensor.dot (Loss.Cosine.fiberLossDeriv
        (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r))
        (Tensor.ofCoordFn fun r => y (s.reduceSource dims keepdim o r)) epsilon)
        (Tensor.ofCoordFn fun r => dx (s.reduceSource dims keepdim o r)) :=
  Tensor.get_ofCoordFn _ o

/-- A reduction over every axis has one output coordinate. -/
theorem subsingleton_reduce_finRange (keepdim : Bool) :
    Subsingleton (s.reduce (List.finRange s.rank) keepdim).Coord :=
  (Shape.Coord.equivFin _).subsingleton_congr.mpr
    (by rw [Shape.size_reduce_finRange]; infer_instance)

/-- Over every axis, `cosineLossBackward` is `Loss.Cosine.fiberLossDeriv` of the two whole tensors
scaled by the upstream gradient at its one entry. -/
theorem cosineLossBackward_finRange (x y : Tensor α s) (keepdim : Bool) (epsilon : α)
    (g : Tensor α (s.reduce (List.finRange s.rank) keepdim))
    (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    cosineLossBackward x y (List.finRange s.rank) keepdim epsilon g =
      Tensor.scale (Loss.Cosine.fiberLossDeriv x y epsilon) (g o) := by
  have := subsingleton_reduce_finRange (s := s) keepdim
  refine Tensor.ext fun c => ?_
  rw [cosineLossBackward, ofFibers_apply, Subsingleton.elim (broadcastSource _ _ c) o,
    ofFn_reduceSource_finRange, ofFn_reduceSource_finRange,
    Loss.Cosine.fiberLossDeriv_castShape]
  simp only [Tensor.scale, map_castShape, castShape_apply]
  congr 1
  apply Shape.Coord.ext_index
  intro k hk
  simp [index_listedCoord, hk, Shape.listedAxis]

/-- Over every axis, an entry of `cosineLossJvp` is the dot product of
`Loss.Cosine.fiberLossDeriv` of the two whole tensors with `dx`. -/
theorem cosineLossJvp_finRange (x y dx : Tensor α s) (keepdim : Bool) (epsilon : α)
    (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    cosineLossJvp x y dx (List.finRange s.rank) keepdim epsilon o =
      Tensor.dot (Loss.Cosine.fiberLossDeriv x y epsilon) dx := by
  rw [cosineLossJvp_apply, ofFn_reduceSource_finRange, ofFn_reduceSource_finRange,
    ofFn_reduceSource_finRange, Loss.Cosine.fiberLossDeriv_castShape]
  have hdot : ∀ {t u : Shape} (h : t = u) (a b : Tensor α t),
      Tensor.dot (castShape a h) (castShape b h) = Tensor.dot a b := by
    intro t u h a b
    subst h
    rfl
  exact hdot _ _ _

end TorchLean.Tensor

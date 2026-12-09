/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.List
public import TorchLean.Tensor.Rescale

/-!
# Softmax, log-softmax and log-sum-exp along any axes

`softmax x dim mask schedule` and `logSoftmax x dim normalizer` act on every fiber of `x` along
`dim`, at any positive rank. A Boolean `mask` blocks the entries where it is false: a blocked entry
has a zero numerator, so weight zero where the fiber's allowed scores are finite, and every entry of
a fiber without an allowed entry is zero, the finite-scalar form of PyTorch's
`masked_fill(~mask, -inf)` before softmax. The `Softmax.Schedule` says how a fiber is traversed.
`twoPass` applies the stable vector kernel `TorchLean.Softmax.vec` to the fiber and the fiber of
the mask: the axis moves last, the last-axis kernel runs on every row, and the axis moves back. It
keeps the stalled-sum detection and exact replay
(`TorchLean.Softmax.normalizeWeights`). `online blocks` makes one pass over the blocks of the
allowed keys with a running maximum, a fold of the IEEE `TorchLean.Context.maximum`, and a
normalizer rescaled by `exp (old - new)` when a block raises the maximum (`Softmax.onlineStep`,
FlashAttention's schedule), then divides each shifted exponential by the normalizer. From the
running maximum `-∞`, a block of `-∞` scores would make the normalizer NaN, as `-∞ - (-∞)` is NaN
(IEEE 754-2019 invalid operation). The running maximum starts at the first allowed score that is not
`-∞` (`Softmax.onlineStart`), or at `-∞` when every allowed score is `-∞`. Over the reals the two
schedules agree (`Tensor.softmax_online_eq`), and in floating point they can round differently.
Online attention (`Softmax.onlineAttend`) keeps FlashAttention's replay, whose weighted sum is
unnormalized until the end (`Softmax.onlineAttendReplay`), where its result is finite, and otherwise
reruns it on the values divided by a power of two (`Context.rescale`), so a representable average
of large values does not overflow.
Log-softmax keeps its strict-argmax pivot and `log1p` normalizer. Its `LogSoftmax.Normalizer`
says how a fiber is normalized: `oneLevel`, the default, applies `TorchLean.LogSoftmax.vec`, and
`twoLevel` applies `LogSoftmax.twoLevelVec`, which takes the two-level normalizer of Barron,
Gnanapragasam and Tschannen, "A Fix for Softmax and Cross-Entropy" (2026, arXiv:2610.31642) where
the computed sum of the exponentials other than the pivot's is zero and the test
`LogSoftmax.isTwoLevelCandidate` holds: the exponentials of the other entries are taken relative to
the largest of them, the runner-up `LogSoftmax.runnerUp`, and that log-sum-exp enters the normalizer
through a softplus. Where `log1p` of the inner sum is not finite, as when the sum overflows,
`LogSoftmax.log1pSum` takes it from the exponentials divided by a power of two
(`Context.rescale`). Cross-entropy of logits against class weights (`Op.crossEntropy`) uses
`twoLevel`; `Op.logSoftmax`, and so cross-entropy against class indices, uses `oneLevel`. An entry
of the two-level result is finite wherever that entry of `LogSoftmax.vec` is
(`LogSoftmax.twoLevelVec_finite`).

`softmaxBackward x dY dim mask` is the softmax VJP at the logits `x`, zero on a fiber without an
allowed entry and at blocked entries where the scores and the upstream gradient are finite, and
`maskedSoftmaxBackward x mask dY dim` is its masked case, the pullback of `Op.maskedSoftmax`.
`logSoftmaxJVP y dx dim` and `logSoftmaxBackward y dY dim` are the log-softmax JVP and VJP at the
output `y`. Each acts on the fibers along `dim` in the same way, with the centered and pivoted
vector formulas of `Activation`.

`logsumexp x dims keepdim` reduces over several axes. Each entry reads its fiber in row-major
order, takes the first strict maximum as pivot and adds to it `log1p` of the sum of the other
shifted exponentials. An infinite pivot cannot be shifted out, so that fiber gives the `log` of the
sum of its exponentials, as `torch.logsumexp` does.

We wrote the kernels by hand. The online schedule is the forward pass of FlashAttention-2 (Dao,
2023, arXiv:2307.08691, Algorithm 1 of Sec. 3.1.1): each block's exponentials are taken against
the raised maximum, and the weighted sum stays unscaled until one division at the end. Algorithm 1
starts the running maximum at `-∞` (its line 5), and `onlineStart` is where we part from it.
`logsumexpFiber` is line 7 of Algorithm 4.1 in Blanchard, Higham and Higham (2019,
arXiv:1909.03469), `f = a + log1p s` with `s` the sum of the shifted exponentials other than the
pivot's.

The `_apply` lemmas state that an entry of each operator is its kernel applied to the fiber
through that entry.
-/

@[expose] public section

open TorchLean.Softmax
open FloatLib.Numerics (MathFunctions)

/-! ## Schedules -/

namespace TorchLean.Softmax

/-- The keys of a fiber split into consecutive blocks of `size` keys, the last one possibly
shorter, with `size = 0` keeping all keys in one block. -/
structure BlockPartition where
  /-- The number of keys in every block but the last. -/
  size : Nat
  deriving DecidableEq, Repr, Inhabited

/-- How softmax and attention pass over the keys of a fiber: `twoPass` finds the maximum and the
normalizer before the weights, and `online blocks` makes one pass over the blocks with a running
maximum and a normalizer rescaled by `exp (old - new)` when a block raises it, as FlashAttention
does. -/
inductive Schedule where
  /-- Find the maximum and the normalizer before the weights. -/
  | twoPass
  /-- One pass over the blocks with a running maximum and a rescaled normalizer. -/
  | online (blocks : BlockPartition)
  deriving DecidableEq, Repr, Inhabited

/-- One key block of the online schedule: raise the running maximum over the block's scores with
the IEEE `Context.maximum`, rescale the normalizer and the weighted sum by `exp (old - new)`, and
add the block's weights to the normalizer and their products with the values to the weighted sum.
`round` is applied to each weight before the product and `roundSum` before the sum, as when the
weights are stored in a narrower format for the matrix product: FlashAttention sums the unrounded
weights (`roundSum = id`), and summing the stored ones (`roundSum = round`) keeps the weights of
the two sums equal. -/
def onlineStep {β : Type} [Context β]
    (exp roundSum round : β → β) (state : β × β × β) (block : List (β × β)) : β × β × β :=
  let m := block.foldl (fun m e => Context.maximum m e.1) state.1
  let scale := exp (state.1 - m)
  (m, scale * state.2.1 + block.foldl (fun l e => l + roundSum (exp (e.1 - m))) 0,
    scale * state.2.2 + block.foldl (fun o e => o + round (exp (e.1 - m)) * e.2) 0)

/-- The online softmax average of one query and one value coordinate: fold the blocks of
`(score, value)` pairs from the running maximum `start` and empty sums, then divide the weighted
sum by the normalizer. In IEEE arithmetic it is NaN when `start = -∞`, the first block's scores are
all `-∞` and `exp` maps NaN to NaN, since `-∞ - (-∞)` is NaN (IEEE 754-2019 invalid operation) and
`onlineStep` then gives NaN sums. -/
def onlineAverage {β : Type} [Context β]
    (exp roundSum round : β → β) (start : β) (blocks : List (List (β × β))) : β :=
  let state := blocks.foldl (onlineStep exp roundSum round) (start, 0, 0)
  state.2.2 / state.2.1

end TorchLean.Softmax

namespace TorchLean.Softmax

variable {α : Type} [TorchLean.Storage α] [Context α]

/-- The allowed keys of a fiber in index order, each as its score and its value. -/
def onlineKeys {n : Nat} (score value : Fin n → α) (allowed : Fin n → Bool) : List (α × α) :=
  ((List.finRange n).filter allowed).map fun j => (score j, value j)

/-- The first score of the keys `first :: rest` that is not `-∞`, or `first.1` when every score is
`-∞`. `onlineWeight` and `onlineAttend` start the running maximum there, since `onlineStep` from
the running maximum `-∞` over a block of `-∞` scores gives NaN sums, from the invalid operation
`-∞ - (-∞)` of IEEE 754-2019. -/
def onlineStart {β : Type} [Context β] (first : β × β) (rest : List (β × β)) : β :=
  (((first :: rest).find? fun e => !Algebraic.isInf e.1 || e.1 > 0).getD first).1

/-- `onlineStart first rest` is `first.1` when `Algebraic.isInf first.1 = false`. -/
theorem onlineStart_of_isInf_eq_false {β : Type} [Context β] (first : β × β)
    (rest : List (β × β)) (h : Algebraic.isInf first.1 = false) :
    onlineStart first rest = first.1 := by
  simp [onlineStart, h]

/-- The online softmax weight of key `j`: one pass of `onlineStep` over the blocks of the allowed
keys from `onlineStart` gives the maximum `M` and the normalizer `l`, and the weight is
`exp (score j - M) / l` at an allowed key and `0` at a blocked one or when no key is allowed. -/
def onlineWeight {n : Nat} (blocks : BlockPartition) (score : Fin n → α) (allowed : Fin n → Bool)
    (j : Fin n) : α :=
  match onlineKeys score (fun _ => 0) allowed with
  | [] => 0
  | first :: rest =>
    let state := (List.toChunks blocks.size (first :: rest)).foldl
      (onlineStep MathFunctions.exp id id) (onlineStart first rest, 0, 0)
    if allowed j then MathFunctions.exp (score j - state.1) / state.2.1 else 0

/-- FlashAttention's replay of the online attention output of one query and one value
coordinate: `onlineAverage` over the blocks of the allowed keys from `onlineStart`, and `0` when no
key is allowed. Its weighted sum stays unnormalized until the end, so it can overflow where the
average does not: two keys of score `0` and value `2 ^ 1023` in binary64 sum to `+∞` before the
division by `2`. -/
def onlineAttendReplay {n : Nat} (blocks : BlockPartition) (score value : Fin n → α)
    (allowed : Fin n → Bool) : α :=
  match onlineKeys score value allowed with
  | [] => 0
  | first :: rest =>
    onlineAverage MathFunctions.exp id id (onlineStart first rest)
      (List.toChunks blocks.size (first :: rest))

/-- The online attention output of one query and one value coordinate: `onlineAttendReplay` where
it is finite, else the replay on the values divided by a power of two, multiplied back
(`Context.rescale`). The scores and so the weights do not change. -/
def onlineAttend {n : Nat} (blocks : BlockPartition) (score value : Fin n → α)
    (allowed : Fin n → Bool) : α :=
  Context.rescale (onlineAttendReplay blocks score value allowed) value fun scaled c =>
    onlineAttendReplay blocks score scaled allowed / c

omit [TorchLean.Storage α] in
/-- `onlineAttend` is `onlineAttendReplay` where that is finite. -/
theorem onlineAttend_eq_replay {n : Nat} (blocks : BlockPartition) (score value : Fin n → α)
    (allowed : Fin n → Bool)
    (h : Context.isFinite (onlineAttendReplay blocks score value allowed) = true) :
    onlineAttend blocks score value allowed = onlineAttendReplay blocks score value allowed :=
  Context.rescale_eq_self _ _ h

end TorchLean.Softmax

/-! ## Log-softmax kernels -/

namespace TorchLean.LogSoftmax

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- The runner-up of `t` beside `p`. Starting from `Fin.last n` when `p = 0` and from `0`
otherwise, a left-to-right scan over the indices other than `p` moves to each entry strictly
larger than the current one. Without NaN entries it ends at a largest entry other than the one at
`p`. With two or more entries it differs from `p` (`runnerUp_ne`), and with one entry it is `p`. -/
def runnerUp {n : Nat} (t : Tensor α [n + 1]) (p : Fin (n + 1)) : Fin (n + 1) :=
  (List.finRange (n + 1)).foldl
    (fun best j => if j ≠ p ∧ t.getScalar j > t.getScalar best then j else best)
    (if p = 0 then Fin.last n else 0)

/-- `log1p` of the sum of the entries of `inner`. Where that is not finite, the first finite
`log (c + Σ i, y i) - log c` for `k = 1, ..., Nat.log2 n + 2`, where `y` is the entries divided by
`2 ^ k` and `c = 1 / 2 ^ k` (`Context.rescale`), or the unscaled value when none is finite. Over ℝ
the two agree: `log (c * (1 + Σ i, x i)) - log c = log1p (Σ i, x i)` for `c > 0` and
`1 + Σ i, x i > 0`. -/
def log1pSum {n : Nat} (inner : Tensor α [n]) : α :=
  Context.rescale (Context.log1p (Tensor.sum inner)) inner.getScalar fun y c =>
    MathFunctions.log (c + Tensor.sum (Tensor.ofFn y)) - MathFunctions.log c

/-- Whether `twoLevelVec` takes the two-level normalizer at `t`. With the pivot
`p = Softmax.pivot t` and the runner-up `q = runnerUp t p`, it holds when `q ≠ p`, neither `t p`
nor `t q` is infinite, the computed tail `Σ_{j ≠ p} exp (t j - t p)` is zero, and the computed
`exp s` of the log-sum-exp `s = (t q - t p) + log1p (Σ_{j ∉ {p, q}} exp (t j - t q))` of the
other classes, its `log1p` of the sum taken by `log1pSum`, and every entry of the two-level result
`(t i - t p) - log1p (exp s)` are finite (`Context.isFinite`: neither infinite nor NaN). The
definition is irreducible, so the roundoff analysis keeps the test as one opaque branch guard. -/
@[irreducible] def isTwoLevelCandidate {n : Nat} (t : Tensor α [n + 1]) : Bool :=
  let p : Fin (n + 1) := Softmax.pivot t
  let q := runnerUp t p
  let shifted := t - Tensor.full _ (t.getScalar p)
  let tail : Tensor α [n + 1] := Tensor.ofFn fun i =>
    if i = p then 0 else MathFunctions.exp (shifted.getScalar i)
  let inner : Tensor α [n + 1] := Tensor.ofFn fun i =>
    if i = p ∨ i = q then 0 else MathFunctions.exp (t.getScalar i - t.getScalar q)
  let others := MathFunctions.exp (shifted.getScalar q + log1pSum inner)
  let twoLevel := shifted - Tensor.full _ (Context.log1p others)
  decide (q ≠ p) && !Algebraic.isInf (t.getScalar p) && !Algebraic.isInf (t.getScalar q) &&
    Tensor.sum tail == 0 && Context.isFinite others &&
    (List.finRange (n + 1)).all fun i => Context.isFinite (twoLevel.getScalar i)

/-- Log-softmax of one fiber `t` with the two-level normalizer: `LogSoftmax.vec t` unless
`isTwoLevelCandidate t` holds. In that case, with the pivot `p = Softmax.pivot t` and the runner-up
`q = runnerUp t p`, the log-sum-exp of the classes other than `p`,
`s = (t q - t p) + log1p (Σ_{j ∉ {p, q}} exp (t j - t q))`, has its inner sum shifted by its
largest entry `t q` and its `log1p` of that sum taken by `log1pSum`, and entry `i` is
`(t i - t p) - log1p (exp s)`, the two-level normalizer of Barron, Gnanapragasam and Tschannen.
Over ℝ both forms are the log-softmax (`LogSoftmax.twoLevelVec_real`). -/
def twoLevelVec {n : Nat} (t : Tensor α [n]) : Tensor α [n] :=
  match n with
  | 0 => t
  | n + 1 =>
      if isTwoLevelCandidate t then
        let p : Fin (n + 1) := Softmax.pivot t
        let q := runnerUp t p
        let shifted := t - Tensor.full _ (t.getScalar p)
        let inner : Tensor α [n + 1] := Tensor.ofFn fun i =>
          if i = p ∨ i = q then 0 else MathFunctions.exp (t.getScalar i - t.getScalar q)
        let others := shifted.getScalar q + log1pSum inner
        shifted - Tensor.full _ (Context.log1p (MathFunctions.exp others))
      else LogSoftmax.vec t

/-- With two or more entries the runner-up differs from the index it leaves out. -/
theorem runnerUp_ne {n : Nat} (t : Tensor α [n + 1]) (p : Fin (n + 1)) (hn : n ≠ 0) :
    runnerUp t p ≠ p := by
  unfold runnerUp
  suffices h : ∀ (l : List (Fin (n + 1))) (b : Fin (n + 1)), b ≠ p →
      l.foldl (fun best j => if j ≠ p ∧ t.getScalar j > t.getScalar best then j else best) b ≠
        p from
    h _ _ (by
      by_cases hp : p = 0
      · rw [ite_eq_left hp, hp]
        intro h
        exact hn (by simpa [Fin.ext_iff] using h)
      · rw [ite_eq_right hp]
        exact Ne.symm hp)
  intro l
  induction l with
  | nil => exact fun b hb => hb
  | cons j l ih =>
      intro b hb
      rw [List.foldl_cons]
      apply ih
      by_cases h : j ≠ p ∧ t.getScalar j > t.getScalar b
      · rw [ite_eq_left h]
        exact h.1
      · rw [ite_eq_right h]
        exact hb

/-- The two-level test implies that the runner-up differs from the pivot. -/
theorem runnerUp_ne_of_isTwoLevelCandidate {n : Nat} {t : Tensor α [n + 1]}
    (h : isTwoLevelCandidate t = true) :
    runnerUp t (Softmax.pivot t) ≠ Softmax.pivot t :=
  fun hq => by simp [isTwoLevelCandidate, hq] at h

/-- For every scalar type and every length, an entry of `twoLevelVec t` is finite
(`Context.isFinite`) wherever that entry of `LogSoftmax.vec t` is: on the two-level branch every
entry is finite, and otherwise the two agree. -/
theorem twoLevelVec_finite {n : Nat} (t : Tensor α [n + 1]) (i : Fin (n + 1))
    (h : Context.isFinite ((LogSoftmax.vec t).getScalar i) = true) :
    Context.isFinite ((twoLevelVec t).getScalar i) = true := by
  simp only [twoLevelVec]
  split_ifs with htwo
  · unfold isTwoLevelCandidate at htwo
    simp only [Bool.and_eq_true, List.all_eq_true] at htwo
    exact htwo.2 i (List.mem_finRange i)
  · exact h

/-- How log-softmax normalizes a fiber. Both shift by the pivot `p = Softmax.pivot t`, and over ℝ
both are the log-softmax (`Tensor.logSoftmax_real`). In floating point the two-level normalizer
differs where the one-level tail `Σ_{j ≠ p} exp (t j - t p)` rounds to zero. -/
inductive Normalizer where
  /-- `LogSoftmax.vec`: `log1p` of the tail of the pivot. -/
  | oneLevel
  /-- `LogSoftmax.twoLevelVec`: `LogSoftmax.vec` unless the tail rounds to zero and the two-level
  test `isTwoLevelCandidate` holds, then `log1p` of the exponential of the log-sum-exp of the other
  entries, whose inner sum is shifted by the runner-up. -/
  | twoLevel
  deriving DecidableEq, Repr, Inhabited

/-- The vector kernel of a normalizer: `LogSoftmax.vec` or `LogSoftmax.twoLevelVec`. -/
def Normalizer.vec {n : Nat} : Normalizer → Tensor α [n] → Tensor α [n]
  | .oneLevel => LogSoftmax.vec
  | .twoLevel => LogSoftmax.twoLevelVec

@[simp] theorem Normalizer.vec_oneLevel {n : Nat} (t : Tensor α [n]) :
    Normalizer.oneLevel.vec t = LogSoftmax.vec t := rfl

@[simp] theorem Normalizer.vec_twoLevel {n : Nat} (t : Tensor α [n]) :
    Normalizer.twoLevel.vec t = LogSoftmax.twoLevelVec t := rfl

/-- Log-softmax along the last axis with `normalizer`: `normalizer.vec` on every row (recurses
over outer dimensions). -/
def innermost {s : Shape} (x : Tensor α s) (normalizer : Normalizer := .oneLevel) : Tensor α s :=
  Tensor.lastAxisMap 0 (fun _ => normalizer.vec) x

/-- Last-axis log-softmax at a coordinate: the kernel of the normalizer on the row through it, `0`
on a scalar. -/
theorem innermost_apply {s : Shape} (x : Tensor α s) (normalizer : Normalizer) (p : s.Coord) :
    (innermost x normalizer) p =
      if s = .scalar then 0
      else (normalizer.vec (x.row p)).getScalar (Shape.Coord.getLast p) :=
  Tensor.lastAxisMap_apply 0 (fun _ => normalizer.vec) x p

end TorchLean.LogSoftmax

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-! ## Softmax -/

/-- Softmax of `x` along `dim` by `schedule`, with the entries where `mask` is false given a zero
numerator (weight zero where the allowed scores are finite): two-pass applies `Softmax.vec` to
every fiber along `dim` with the fiber of the mask, and the online schedule
`Softmax.onlineWeight`. -/
def softmax (x : Tensor α s) (dim : Fin s.rank) (mask : Option (Tensor Bool s) := none)
    (schedule : Softmax.Schedule := .twoPass) : Tensor α s :=
  match schedule, mask with
  | .twoPass, none => alongAxis dim (fun x => Softmax.innermost x) x
  | .twoPass, some mask => alongAxis₂ dim (fun x mask => Softmax.innermost x (some mask)) x mask
  | .online blocks, mask =>
    Tensor.ofCoordFn fun c =>
      Softmax.onlineWeight blocks (x.fiber dim c).getScalar
        (fun j => mask.elim true fun mask => (mask.fiber dim c).getScalar j)
        (Shape.Coord.axisEquiv dim (shape := s) c).1

/-- An entry of `softmax x dim mask` is the vector softmax of the fibers of the scores and the mask
through it, at its index along `dim`. -/
theorem softmax_apply (x : Tensor α s) (dim : Fin s.rank) (mask : Option (Tensor Bool s))
    (c : s.Coord) :
    (softmax x dim mask) c = (Softmax.vec (x.fiber dim c) (mask.map (·.fiber dim c))).getScalar
      (Shape.Coord.axisEquiv dim (shape := s) c).1 := by
  cases mask with
  | none => exact alongAxis_apply (fun x => Softmax.innermost x) (fun _ => rfl) dim x c
  | some mask =>
      exact alongAxis₂_apply (fun x mask => Softmax.innermost x (some mask)) (fun _ _ => rfl)
        dim x mask c

/-- Along the last axis, `softmax x dim mask` is `Softmax.innermost`. -/
theorem softmax_last (x : Tensor α s) (mask : Option (Tensor Bool s)) (h : s.rank - 1 < s.rank) :
    softmax x ⟨s.rank - 1, h⟩ mask = Softmax.innermost x mask := by
  cases mask with
  | none =>
      exact alongAxis_of_last _ (fun x => Softmax.innermost x) x
        (show s.rank - 1 + 1 = s.rank by omega)
  | some mask =>
      exact alongAxis₂_of_last _ (fun x mask => Softmax.innermost x (some mask)) x mask
        (show s.rank - 1 + 1 = s.rank by omega)

/-- An entry of the online softmax is `Softmax.onlineWeight` of the fiber through it, at
its index along `dim`. -/
theorem softmax_online_apply (x : Tensor α s) (dim : Fin s.rank) (mask : Option (Tensor Bool s))
    (blocks : Softmax.BlockPartition) (c : s.Coord) :
    (softmax x dim mask (.online blocks)) c =
      Softmax.onlineWeight blocks (x.fiber dim c).getScalar
        (fun j => mask.elim true fun mask => (mask.fiber dim c).getScalar j)
        (Shape.Coord.axisEquiv dim (shape := s) c).1 :=
  Tensor.get_ofCoordFn _ c

/-- The softmax VJP along `dim` at the logits `x` and the upstream gradient `dY`: the centered row
pullback `Softmax.innermostBackward` on every fiber along `dim`, with the fiber of the mask. It is
zero on a fiber without an allowed entry and at blocked entries where the scores and `dY` are
finite. With a mask, the mask is paired with `dY` so that each fiber's pullback is computed once,
moving `dim` last in two tensors. -/
def softmaxBackward (x dY : Tensor α s) (dim : Fin s.rank)
    (mask : Option (Tensor Bool s) := none) : Tensor α s :=
  match mask with
  | none => alongAxis₂ dim (fun x dY => Softmax.innermostBackward x dY) x dY
  | some mask =>
      alongAxis₂ dim (fun x maskGrad => Softmax.innermostBackward x (Tensor.map Prod.snd maskGrad)
        (some (Tensor.map Prod.fst maskGrad))) x (zipWith Prod.mk mask dY)

/-- An entry of `softmaxBackward x dY dim mask` is the vector pullback on the fibers through it, at
its index along `dim`. -/
theorem softmaxBackward_apply (x dY : Tensor α s) (dim : Fin s.rank)
    (mask : Option (Tensor Bool s)) (c : s.Coord) :
    softmaxBackward x dY dim mask c =
      (Softmax.innermostBackward (x.fiber dim c) (dY.fiber dim c)
        (mask.map (·.fiber dim c))).getScalar (Shape.Coord.axisEquiv dim (shape := s) c).1 := by
  cases mask with
  | none =>
      exact alongAxis₂_apply (fun x dY => Softmax.innermostBackward x dY) (fun _ _ => rfl)
        dim x dY c
  | some mask =>
      refine (alongAxis₂_apply (fun x maskGrad => Softmax.innermostBackward x
        (Tensor.map Prod.snd maskGrad) (some (Tensor.map Prod.fst maskGrad)))
        (fun first second => ?_) dim x (zipWith Prod.mk mask dY) c).trans ?_
      · show Tensor.stackLeading _ = _
        simp only [Tensor.unstack_map, Option.map_some]
      have hmask : Tensor.map Prod.fst ((zipWith Prod.mk mask dY).fiber dim c) =
          mask.fiber dim c := by
        apply Tensor.ext
        intro j
        simp [fiber_apply]
      have hgrad : Tensor.map Prod.snd ((zipWith Prod.mk mask dY).fiber dim c) =
          dY.fiber dim c := by
        apply Tensor.ext
        intro j
        simp [fiber_apply]
      simp only [hmask, hgrad, Option.map_some]

/-- The VJP of `softmax x dim (some mask)` at `dY`, the pullback of `Op.maskedSoftmax`: the masked
case of `softmaxBackward`. -/
def maskedSoftmaxBackward (x : Tensor α s) (mask : Tensor Bool s) (dY : Tensor α s)
    (dim : Fin s.rank) : Tensor α s :=
  softmaxBackward x dY dim (some mask)

/-- An entry of `maskedSoftmaxBackward x mask dY dim` is the vector pullback on the fibers of the
scores, the mask and `dY` through it, at its index along `dim`. -/
theorem maskedSoftmaxBackward_apply (x : Tensor α s) (mask : Tensor Bool s) (dY : Tensor α s)
    (dim : Fin s.rank) (c : s.Coord) :
    maskedSoftmaxBackward x mask dY dim c =
      (Softmax.innermostBackward (x.fiber dim c) (dY.fiber dim c)
        (some (mask.fiber dim c))).getScalar (Shape.Coord.axisEquiv dim (shape := s) c).1 :=
  softmaxBackward_apply x dY dim (some mask) c

/-! ## Log-softmax -/

/-- Log-softmax of `x` along `dim` with `normalizer`: `normalizer.vec` on every fiber along `dim`,
`LogSoftmax.vec` by default and `LogSoftmax.twoLevelVec` with `.twoLevel`, computed by moving `dim`
last, applying the last-axis kernel and moving it back. The definition matches on `normalizer`, so
`#roundoff_coverage` analyzes one route per normalizer. -/
def logSoftmax (x : Tensor α s) (dim : Fin s.rank)
    (normalizer : LogSoftmax.Normalizer := .oneLevel) : Tensor α s :=
  match normalizer with
  | .oneLevel => alongAxis dim (fun x => LogSoftmax.innermost x .oneLevel) x
  | .twoLevel => alongAxis dim (fun x => LogSoftmax.innermost x .twoLevel) x

/-- An entry of `logSoftmax x dim normalizer` is the kernel of the normalizer on the fiber through
it, at its index along `dim`. -/
theorem logSoftmax_apply (x : Tensor α s) (dim : Fin s.rank)
    (normalizer : LogSoftmax.Normalizer) (c : s.Coord) :
    (logSoftmax x dim normalizer) c = (normalizer.vec (x.fiber dim c)).getScalar
      (Shape.Coord.axisEquiv dim (shape := s) c).1 := by
  cases normalizer <;>
    exact alongAxis_apply (fun x => LogSoftmax.innermost x _) (fun _ => rfl) dim x c


/-- The log-softmax JVP along `dim` at the output `y`: the pivoted row JVP of
`LogSoftmax.innermostJVP` on every fiber along `dim`. -/
def logSoftmaxJVP (y dx : Tensor α s) (dim : Fin s.rank) : Tensor α s :=
  alongAxis₂ dim LogSoftmax.innermostJVP y dx

/-- An entry of `logSoftmaxJVP y dx dim` is the vector JVP on the fibers through it. -/
theorem logSoftmaxJVP_apply (y dx : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    logSoftmaxJVP y dx dim c =
      (LogSoftmax.innermostJVP (y.fiber dim c) (dx.fiber dim c)).getScalar
        (Shape.Coord.axisEquiv dim (shape := s) c).1 :=
  alongAxis₂_apply LogSoftmax.innermostJVP
    (fun _ _ => rfl) dim y dx c


/-- The log-softmax VJP along `dim` at the output `y`: the pivoted row pullback of
`LogSoftmax.vecBackward` on every fiber along `dim`. -/
def logSoftmaxBackward (y dY : Tensor α s) (dim : Fin s.rank) : Tensor α s :=
  alongAxis₂ dim LogSoftmax.innermostBackward y dY

/-- An entry of `logSoftmaxBackward y dY dim` is the vector pullback on the fibers through it. -/
theorem logSoftmaxBackward_apply (y dY : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    logSoftmaxBackward y dY dim c =
      (LogSoftmax.vecBackward (y.fiber dim c) (dY.fiber dim c)).getScalar
        (Shape.Coord.axisEquiv dim (shape := s) c).1 :=
  alongAxis₂_apply LogSoftmax.innermostBackward
    (fun _ _ => rfl) dim y dY c


/-! ## Log-sum-exp -/

/-- The log-sum-exp of one fiber listed as a vector: its first strict maximum plus `log1p` of the
sum of the other exponentials shifted by it, and `log 0` when the fiber is empty. At an infinite
pivot, where the shift `∞ - ∞` is NaN, it is the `log` of the sum of the exponentials: `-∞` when
every entry is `-∞`, `+∞` at a `+∞` entry without a NaN, and NaN at a NaN entry. -/
def logsumexpFiber {n : Nat} (t : Tensor α [n]) : α :=
  if h : 0 < n then
    let pivot : Fin n := Softmax.pivot t h
    let largest := t.getScalar pivot
    if Algebraic.isInf largest then
      MathFunctions.log (Tensor.sum (ofFn fun i : Fin n => MathFunctions.exp (t.getScalar i)))
    else
      let shifted := t - Tensor.full _ largest
      let tail : Tensor α [n] := ofFn fun i =>
        if i = pivot then 0 else MathFunctions.exp (shifted.getScalar i)
      largest + Context.log1p (Tensor.sum tail)
  else MathFunctions.log 0

/-- Log-sum-exp of `x` over the axes `dims`: each entry is `logsumexpFiber` of its fiber
in row-major order of `x`. `keepdim` keeps the listed axes with extent one. -/
def logsumexp (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool) :
    Tensor α (s.reduce dims keepdim) :=
  Tensor.ofCoordFn fun o =>
    logsumexpFiber (ofFn fun i : Fin (Shape.size (s.selectAxes dims)) =>
      x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)))

/-- An entry of `logsumexp x dims keepdim` is the log-sum-exp of its fiber in row-major order. -/
theorem logsumexp_apply (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (o : (s.reduce dims keepdim).Coord) :
    logsumexp x dims keepdim o =
      logsumexpFiber (ofFn fun i : Fin (Shape.size (s.selectAxes dims)) =>
        x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))) :=
  Tensor.get_ofCoordFn _ o

end TorchLean.Tensor

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Statistics
public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Tensor.Layers.Normalization.BatchNorm
public import TorchLean.Tensor.Layers.Normalization.LayerNorm
public import TorchLean.Tensor.Layers.Normalization.RMSNorm
public import TorchLean.Tensor.Reduce.Axes

/-!
# Layer, RMS, batch and group normalization over any axes

`layerNorm x dims gamma beta epsilon order` normalizes every fiber of `x` over the axes `dims`, at
any rank. Each fiber has its mean subtracted, and the centered fiber is divided by
`scale = maximum (max |centered|) (sqrt |epsilon|)` (`Tensor.normalizationScale`, gradient stopped).
`var` with `rescale := false` takes the two-pass population variance `v` of the scaled fiber,
centering it a second time, and each scaled entry is divided by `sqrt (v + epsilon / scale / scale)`
before `gamma` scales and `beta` shifts it. No unscaled square is summed, so a fiber whose sum of
squared deviations overflows the format, but whose variance does not, normalizes without overflow:
in binary16, four entries at `±128` give `±1`. The mean is the unscaled sum of the entries divided
by their count, and that sum, or an entry less the mean, can overflow on a finite fiber, such as
`[32544, 32992]` in binary16. The scale of the fiber is then not finite and every entry it
normalizes is NaN, and each is taken from the same computation on the fiber divided by
`p = 2 ^ (Nat.log2 n + 2)` for its `n` entries, where that is finite (`Tensor.orFiniteWhere`),
before `gamma` and `beta` apply. This fiber gives about `±1`. That computation divides
`sqrt |epsilon|` by `p`, since `epsilon / p ^ 2` rounds to zero at the least subnormal `epsilon` of
binary16, so a constant fiber that overflows, such as `[40000, 40000]` there, gives `beta`. Where
the division by `p` stops the sum of the fiber from growing, the centered entries are not zero:
4096 entries `64` normalize to `2.828125` at unit `gamma` and zero `beta`. A fiber whose scale is
finite keeps its entries, so a variance below zero gives NaN. In real arithmetic with a nonnegative
`epsilon`, each entry is the centered entry over `sqrt (variance + epsilon)`, as in PyTorch's
`F.layer_norm`. `gamma` and `beta` are indexed by the axes `dims` and broadcast along the others.

`rmsNorm x dims gamma epsilon order` divides every fiber of `x` over `dims` by
`scale = maximum (maxAbs fiber) (sqrt |epsilon|)`, with the gradient stopped, then by
`sqrt (m + epsilon / scale / scale)` for the mean `m` of the squared scaled fiber
(`Normalization.rmsFibers`), and multiplies by `gamma` along `dims`. Dividing by `scale` first
avoids summing unscaled squares. In real arithmetic, with a nonnegative `epsilon` and a positive
scale, the result is `x / sqrt (mean x^2 + epsilon) * gamma`, as in PyTorch's `F.rms_norm` with
`normalized_shape` the trailing axes.

`batchNorm x dim gamma beta stats epsilon order` normalizes with one mean and variance per index
along the channel axis `dim`. With `.batch` they are the mean and the population variance over every
other axis. That variance is the mean of the squared centered entries after their division by
`Tensor.normalizationScale`, so that, as in `groupNorm`, no unscaled square is summed. With
`.running mean var` they are supplied, as at inference. A variance plus epsilon that overflows is
quartered before its root (`BatchNorm.runningStd`), and an entry less its mean that overflows is
recomputed from halved inputs (`BatchNorm.runningNormalized`). With `.batch` a channel whose sum
or centered entries overflow falls back as in `layerNorm`. `layerNorm`, `batchNorm` with `.batch`
and `groupNorm` are one normalization of the fibers over some axes,
`Normalization.normalizedFibers`, which takes the two-pass variance of the scaled fiber for
`layerNorm` and the mean of its squares for the other two, with the scale and bias on the
normalized axes, on the channel axis or on the two axes of a group's channels.

`groupNorm x dim groups gamma beta hGroups epsilon order` splits the channels along `dim` into
`groups` contiguous groups of `k = s.extent dim / groups` channels, and normalizes the fibers over
the last two axes of `x` viewed as `[size before, groups, k, size after]` with `normalizedFibers`.
For every index of the axes before `dim`, each group's entries over its channels and every axis
after `dim` are centered by their mean. They are then divided by `scale = Tensor.normalizationScale`
of the centered group, with the gradient stopped, and by `sqrt (m + epsilon / scale / scale)` for
the mean `m` of the squared scaled group, before `gamma` scales and `beta` shifts each channel. No
unscaled square is summed: in binary16 the squared deviations of four entries at `±128` sum to
`65536`, past the largest finite value, yet the group gives `±1`. A group whose sum or centered
entries overflow falls back as in `layerNorm`. In real arithmetic, with a nonnegative `epsilon` and
a positive scale, each entry is the centered entry over `sqrt (variance + epsilon)`, as in PyTorch's
`GroupNorm` with `dim = 1` (Wu and He, "Group Normalization", 2018, arXiv:1803.08494, Sec. 3.1).

Every sum of a statistic adds in `order` (`Tensor.ReduceOrder`), by default the left fold, which
replays a loop that adds in row-major order. A left fold stalls in a narrow format once its partial
sum outgrows the entries: in binary16 the left fold of `4096` ones is `2048`, so `rmsNorm` of that
fiber gives `1.4140625`, where at `.pairwise` the sum is exact and gives `1`. The rounding error of
a pairwise sum of `n` entries grows with the depth `⌈log₂ (n + 1)⌉` of its tree rather than with
`n`. Under an associative and commutative addition, as over `ℝ`, every order that covers the fiber
computes the left fold (`layerNorm_eq_leftFold`, `rmsNorm_eq_leftFold`, `batchNorm_eq_leftFold`,
`groupNorm_eq_leftFold`). The largest magnitudes of the scales are folds of the IEEE maximum, which
is exact, in index order. The reverse and tangent rules `LayerNorm.backward`, `LayerNorm.jvp`,
`BatchNorm.backward` and `BatchNorm.jvp` take the order too and recompute their statistics in it.

`TorchLean.BatchNorm.runningBackward` is the reverse rule of `batchNorm` with running statistics,
which it holds fixed together with epsilon. Its input gradient divides by the forward's denominator
`BatchNorm.runningStd`, and its scale gradient reads the forward's `BatchNorm.runningNormalized`.

`layerNorm` follows Ba, Kiros and Hinton, "Layer Normalization" (2016, arXiv:1607.06450), with
the statistics of eq. (3) in Sec. 3 and the gain and bias of eq. (4) in Sec. 3.1. `rmsNorm` is
eq. (4) of Zhang and Sennrich, "Root Mean Square Layer Normalization" (NeurIPS 2019,
arXiv:1910.07467), Sec. 4. We typed both in by hand. None of these equations has an epsilon, and
ours sits where torch's does. `batchNorm` with `.batch` is Algorithm 1 of Ioffe and Szegedy,
"Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"
(2015, arXiv:1502.03167), and `groupNorm` is Wu and He's eqs. (1), (2) and (6) over the sets of
their eq. (7). Every variance divides by the count, the biased estimate that the forward passes of
`torch.nn.LayerNorm`, `torch.nn.BatchNorm2d` and `torch.nn.GroupNorm` (PyTorch 2.8 docs) use too.
The default `normalizationEpsilon` is `1e-5`, torch's `eps` for those three. `torch.nn.RMSNorm`
defaults to `torch.finfo(x.dtype).eps`, `2^-23` in binary32, so a caller matching it passes that.
With `.running mean var` the result is step 11 of Ioffe and Szegedy's Algorithm 2 over `ℝ`, and
`batchNorm` never updates the statistics (torch's training mode does, at `momentum=0.1` by
default). Every denominator, with either statistics and in each normalization, is the root of
the sum as it stands, as in torch: NaN where the sum is below zero or NaN in IEEE formats, and over
`ℝ` the root `0` below zero. An IEEE running variance plus epsilon that overflows is quartered
before its root (`BatchNorm.runningStd`).

The Python importer builds group norm, and batch norm over batch statistics, from moments.

* The statistics are reduced over `dims` and broadcast back through the kept and listed axes of
  `TorchLean.Tensor.Reduce.Axes` (`Shape.keptAxis`, `Shape.listedAxis`, `Shape.axesFrom`).
* `var_unscaled_eq_mean_centered_mul_self` writes the two-pass variance over `dims` as the mean of
  the squared deviations from the mean, so `layerNorm` is a composition of means, broadcasts and
  elementwise operations.
* Over the axes from `axis` on, `layerNorm` is layer normalization along the rows of the matrix
  view of `x`, with the same operations in the same order (`layerNorm_axesFrom_eq_reshape`); over
  the trailing axes `normalized` of `lead ++ normalized`, with the scale and bias on `normalized`,
  it is the rule of `Op.layerNorm` (`layerNorm_trailing_eq_reshape`).
-/

@[expose] public section

open TorchLean.Normalization
open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape.Coord (linearize unlinearize unlinearize_linearize)
open TorchLean.Shape (rank rank_eq_length size size_cons)
open TorchLean.Shape (size_eq_prod size_nil)
open TorchLean.Shape.Coord (index_appendEquiv_snd)

namespace TorchLean

open Shape (Coord)

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- Every fiber of `x` over the axes `dims` normalized, scaled by `gamma` and shifted by `beta`,
broadcast to `s` along `gammaDims` and `betaDims`. Each entry less the mean of its fiber is
divided by `scale = normalizationScale` of the centered fiber (gradient stopped), then by
`sqrt (v + epsilon / scale / scale)` for the mean `v` of the squared scaled fiber, which is
recentered first when `recenter` (its two-pass population variance), every sum in `order`. The
scale is not finite where a centered entry or `epsilon` is not finite, as where the fiber's sum or a
centered entry overflows, and every normalized entry of such a fiber is NaN. There a normalized
entry is replaced by the entry of the same computation on `x` divided by
`p = 2 ^ (Nat.log2 n + 2)`, for the `n` entries of a fiber, where that is finite
(`Tensor.orFiniteWhere`). That computation takes `r = sqrt |epsilon| / p`, the larger of `r` and the
largest centered entry as its scale, and `(r / scale) ^ 2` with the sign of `epsilon` in place of
`epsilon / scale / scale`. The two agree in real arithmetic, and the division keeps the fiber's sum
and centered entries from overflowing. With a positive `epsilon` the scale is positive unless
`r` and every computed centered entry of `x / p` round to zero, and a fiber whose computed centered
entries are all zero gives `beta` where `r` is positive. At the least subnormal `epsilon` of
binary16, `epsilon / p ^ 2` rounds to zero, and so does `r` for `2 ^ 11` or more entries: a fiber of
2048 entries `2 ^ 15` gives NaN, `0 / 0`. The sum of 4096 entries `64 / p` stops growing at `8`, so
their centered entries are `1 / 512` and the fiber normalizes to `2.828125` at unit `gamma` and zero
`beta`, not `0`. A fiber with a finite scale keeps its normalized entries, so a variance below zero
gives NaN. `gamma` and `beta` apply to the chosen entries, so an entry that overflows only through
them stays infinite, as in model group normalization (one `Op.batchNorm`, then the gain): in
binary64 the group `[0, 17·2^-1074]` at epsilon `0` and the largest finite gain has the second
entry `∞`, where the exact entry is finite. `Tensor.layerNorm` recenters, with `gamma` and `beta` on
the axes `dims`, and `Tensor.batchNorm` with batch statistics does not, with them on its channel
axis. -/
def Normalization.normalizedFibers {sGamma sBeta : Shape} (x : Tensor α s)
    (dims : List (Fin s.rank)) (recenter : Bool) (gamma : Tensor α sGamma) (beta : Tensor α sBeta)
    {gammaDims : Fin sGamma.rank → Fin s.rank} (hGamma : sGamma.BroadcastDims s gammaDims)
    {betaDims : Fin sBeta.rank → Fin s.rank} (hBeta : sBeta.BroadcastDims s betaDims)
    (epsilon : α) (order : Tensor.ReduceOrder) : Tensor α s :=
  let n := Shape.size (s.selectAxes dims)
  let spread := fun t : Tensor α (s.eraseAxes dims) =>
    Tensor.broadcast t s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims)
  let center := fun x : Tensor α s =>
    let mean := Tensor.map (Algebraic.divNat · (if n = 0 then 1 else n))
      (Tensor.reduce .sum x dims false (order := order))
    x - spread mean
  let normalized := fun (centered : Tensor α s)
      (scale stabilizer : Tensor α (s.reduce dims false)) =>
    let scaled := centered / spread scale
    let variance : Tensor α (s.reduce dims false) :=
      if recenter then Tensor.var scaled dims false (correction := 0) order (rescale := false)
      else Tensor.map (Algebraic.divNat · (if n = 0 then 1 else n))
        (Tensor.reduce .sum (scaled * scaled) dims false (order := order))
    scaled / Tensor.broadcast (Tensor.sqrt (variance + stabilizer)) s (s.keptAxis dims)
      (s.broadcastDims_eraseAxes dims)
  let centered := center x
  let regularizer := Tensor.full (s.reduce dims false) epsilon
  let scale := Tensor.normalizationScale centered dims regularizer
  let p := 2 ^ (Nat.log2 n + 2)
  Tensor.orFiniteWhere (spread scale) (normalized centered scale ((regularizer / scale) / scale))
      (fun _ =>
        let centered := center (Tensor.map (Algebraic.divNat · p) x)
        let root := Tensor.full (s.reduce dims false)
          (Algebraic.divNat (MathFunctions.sqrt (Max.max (Algebraic.abs epsilon) 0)) p)
        let scale := Tensor.detach
          (Tensor.maximum (Tensor.normalizationScale centered dims (Tensor.full _ 0)) root)
        let ratio := root / scale
        normalized centered scale (Tensor.map (Algebraic.copysign · epsilon) (ratio * ratio))) *
    Tensor.broadcast gamma s gammaDims hGamma + Tensor.broadcast beta s betaDims hBeta

/-- Layer normalization of `x` over the axes `dims`: each entry less the mean of its fiber, divided
by `scale = normalizationScale` of the centered fiber (gradient stopped), then by
`sqrt (v + epsilon / scale / scale)` for the population variance `v` of the scaled fiber, then
scaled by `gamma` and shifted by `beta` along `dims`, every sum in `order`, with the fallback of
`Normalization.normalizedFibers` in a fiber whose scale is not finite: binary64 `[2^1023, 2^1023]`
gives `0`s. -/
def Tensor.layerNorm (x : Tensor α s) (dims : List (Fin s.rank))
    (gamma beta : Tensor α (s.selectAxes dims)) (epsilon : α := TorchLean.normalizationEpsilon)
    (order : Tensor.ReduceOrder := .leftFold) : Tensor α s :=
  Normalization.normalizedFibers x dims true gamma beta (s.broadcastDims_selectAxes dims)
    (s.broadcastDims_selectAxes dims) epsilon order

/-- RMS normalization of `x` over the axes `dims`: each fiber divided by its root mean square as
`Normalization.rmsFibers` divides it, by `scale = maximum (maxAbs fiber) (sqrt |epsilon|)` (IEEE
maximum, gradient stopped) and then by `sqrt (m + epsilon / scale / scale)` for the mean `m` of the
squared scaled fiber, its sum in `order`, then multiplied by `gamma` along `dims`. A large fiber can
still overflow in a narrow format, and nonfinite entries have no real normalization guarantee. -/
def Tensor.rmsNorm (x : Tensor α s) (dims : List (Fin s.rank))
    (gamma : Tensor α (s.selectAxes dims))
    (epsilon : α := TorchLean.normalizationEpsilon) (order : Tensor.ReduceOrder := .leftFold) :
    Tensor α s :=
  (Normalization.rmsFibers x dims epsilon order).1 *
    broadcast gamma s (s.listedAxis dims) (s.broadcastDims_selectAxes dims)

/-- The statistics that `batchNorm` normalizes with. -/
inductive BatchNorm.Stats (α : Type) [Storage α] (c : Nat)
  /-- The mean and variance of the input over every axis but the channel axis. -/
  | batch
  /-- Supplied running mean and variance per channel. -/
  | running (mean var : Tensor α [c])

omit [Storage α] in
/-- The denominator `sqrt (var + epsilon)` of batch normalization with running statistics at one
channel, or, where the sum `var + epsilon` is not finite, `h + h` for the root `h` of
`var / 4 + epsilon / 4`, where that is finite (`Context.orFinite`). The two agree in real
arithmetic, and quartering the terms before the root keeps their sum from overflowing: binary64
`var = epsilon = 2^1023`, whose sum overflows, gives `2^512`. A finite sum keeps its root, so a sum
below zero gives NaN even where its quarters round to zero, as binary64 `var = -2^-1074` at
`epsilon = 0` does. -/
def BatchNorm.runningStd (var epsilon : α) : α :=
  Context.orFinite (MathFunctions.sqrt (var + epsilon)) fun _ =>
    let half := MathFunctions.sqrt (Algebraic.divNat var 4 + Algebraic.divNat epsilon 4)
    if Context.isFinite (var + epsilon) then MathFunctions.sqrt (var + epsilon) else half + half

/-- `x` less the broadcast `mean`, divided by the broadcast denominator `BatchNorm.runningStd` of
each channel along `dim`: batch normalization with running statistics before its scale and bias. An
entry that is not finite is replaced by the entry of the same quotient of `x` and `mean` halved by
the denominator halved, where that is finite (`Tensor.orFinite`). The two agree in real arithmetic,
so binary64 `x = 2^1023` at `mean = -2^1023`, `var = 4` and `epsilon = 0`, whose difference
overflows, gives `2^1023`. -/
def BatchNorm.runningNormalized (x : Tensor α s) (dim : Fin s.rank)
    (mean var : Tensor α [s.extent dim]) (epsilon : α) : Tensor α s :=
  let spread := fun t : Tensor α [s.extent dim] =>
    Tensor.broadcast t s _ (s.broadcastDims_axis dim)
  let std := Tensor.map (BatchNorm.runningStd · epsilon) var
  Tensor.orFinite ((x - spread mean) / spread std) fun _ =>
    (Tensor.map (Algebraic.divNat · 2) x - spread (Tensor.map (Algebraic.divNat · 2) mean)) /
      spread (Tensor.map (Algebraic.divNat · 2) std)

/-- Batch normalization of `x` with channels along `dim`, scaled by `gamma` and shifted by `beta`
per channel. With `.batch` each channel is a fiber over every other axis, normalized as
`Normalization.normalizedFibers` normalizes it without recentering: each entry less its channel's
mean is divided by `scale = normalizationScale` of the centered channel (gradient stopped) and by
`sqrt (m + epsilon / scale / scale)` for the mean `m` of its squared scaled entries. An entry
that is not finite in a channel whose scale is not finite is computed again on the channel divided
by a power of two, the same fallback, and that entry can still be nonfinite: a channel of 2048
binary16 entries `2 ^ 15` at the least subnormal `epsilon` gives NaN. The sums of the batch
statistics add in `order`. With `.running mean var` the entry less `mean` is divided by
`sqrt (var + epsilon)`, the root taken per channel and broadcast, with the fallbacks of
`BatchNorm.runningStd` and `BatchNorm.runningNormalized`. -/
def Tensor.batchNorm (x : Tensor α s) (dim : Fin s.rank) (gamma beta : Tensor α [s.extent dim])
    (stats : BatchNorm.Stats α (s.extent dim) := .batch)
    (epsilon : α := TorchLean.normalizationEpsilon) (order : Tensor.ReduceOrder := .leftFold) :
    Tensor α s :=
  match stats with
  | .batch =>
      Normalization.normalizedFibers x (s.otherAxes [dim]) false gamma beta
        (s.broadcastDims_axis dim) (s.broadcastDims_axis dim) epsilon order
  | .running mean var =>
      let spread := fun t : Tensor α [s.extent dim] => broadcast t s _ (s.broadcastDims_axis dim)
      BatchNorm.runningNormalized x dim mean var epsilon * spread gamma + spread beta

/-- The view `[size before, groups, s.extent dim / groups, size after]` of `s` that
`Tensor.groupNorm` normalizes: the axes before `dim` flattened, the groups, the channels of a group
and the axes after `dim` flattened. It is irreducible, so that the roundoff analysis of `groupNorm`
keeps the view, its statistics' shapes and their sizes abstract, as it keeps those of `s` in
`batchNorm`; computed from the list, they make the analysis with mixed error bounds exceed its
heartbeat budget. -/
def Shape.groupedView (s : Shape) (dim : Fin s.rank) (groups : Nat) : Shape :=
  [Shape.size (s.take dim.val), groups, s.extent dim / groups, Shape.size (s.drop (dim.val + 1))]

/-- The view has four axes. -/
theorem Shape.rank_groupedView (s : Shape) (dim : Fin s.rank) (groups : Nat) :
    (s.groupedView dim groups).rank = 4 := rfl

/-- The axes of a group's entries in `s.groupedView dim groups`, its last two. -/
def Shape.groupAxes (s : Shape) (dim : Fin s.rank) (groups : Nat) :
    List (Fin (s.groupedView dim groups).rank) :=
  [⟨2, by simp [Shape.rank_groupedView]⟩, ⟨3, by simp [Shape.rank_groupedView]⟩]

/-- The axes of the channels in `s.groupedView dim groups`, its middle two. -/
def Shape.groupChannelAxes (s : Shape) (dim : Fin s.rank) (groups : Nat) :
    List (Fin (s.groupedView dim groups).rank) :=
  [⟨1, by simp [Shape.rank_groupedView]⟩, ⟨2, by simp [Shape.rank_groupedView]⟩]

/-- The view has the entries of `s` when `groups` divides the channels. -/
theorem Shape.size_groupedView (s : Shape) (dim : Fin s.rank) {groups : Nat}
    (hGroups : groups ∣ s.extent dim) : s.size = (s.groupedView dim groups).size := by
  rw [s.size_eq_take_extent_drop dim]
  conv_lhs => rw [← Nat.div_mul_cancel hGroups]
  simp only [Shape.groupedView, Shape.size_nil, Shape.size_cons, Nat.mul_one]
  rw [Nat.mul_comm (s.extent dim / groups) groups, Nat.mul_assoc]

/-- A group has `s.extent dim / groups` channels at every position after `dim`. -/
theorem Shape.size_groupAxes (s : Shape) (dim : Fin s.rank) (groups : Nat) :
    Shape.size ((s.groupedView dim groups).selectAxes (s.groupAxes dim groups)) =
      s.extent dim / groups * Shape.size (s.drop (dim.val + 1)) := by
  show s.extent dim / groups * (Shape.size (s.drop (dim.val + 1)) * 1) = _
  rw [Nat.mul_one]

/-- The channels of the view are the `s.extent dim` channels of `s` when `groups` divides them. -/
theorem Shape.size_groupChannelAxes (s : Shape) (dim : Fin s.rank) {groups : Nat}
    (hGroups : groups ∣ s.extent dim) : Shape.size [s.extent dim] =
      Shape.size ((s.groupedView dim groups).selectAxes (s.groupChannelAxes dim groups)) := by
  show s.extent dim * 1 = groups * (s.extent dim / groups * 1)
  rw [Nat.mul_one, Nat.mul_one, Nat.mul_div_cancel' hGroups]

attribute [irreducible] Shape.groupedView

/-- Group normalization of `x` with channels along `dim`, split into `groups` contiguous groups of
`s.extent dim / groups` channels: `Normalization.normalizedFibers` without recentering on the view
`s.groupedView dim groups` of `x`, `[size before, groups, s.extent dim / groups, size after]` for
the axes before and after `dim`, over its last two axes, with `gamma` and `beta` viewed as
`[groups, s.extent dim / groups]` along its middle two, viewed back as `s`. Each group's entries,
over its channels and every axis after `dim`, less their mean are divided by
`scale = normalizationScale` of the centered group (gradient stopped), then by
`sqrt (m + epsilon / scale / scale)` for the mean `m` of the squared scaled group, then scaled by
`gamma` and shifted by `beta` per channel, every sum in `order`. An entry that is not finite in a
group whose scale is not finite is computed again on the group divided by a power of two, the
fallback of `normalizedFibers`, and can still be nonfinite: a group of 2048 binary16 entries
`2 ^ 15` at the least subnormal `epsilon` gives NaN. With no axis before `dim` there is one batch
item, and with none after it, one position. A group has no
entries only when `x` has none. -/
def Tensor.groupNorm (x : Tensor α s) (dim : Fin s.rank) (groups : Nat)
    (gamma beta : Tensor α [s.extent dim]) (hGroups : groups ∣ s.extent dim)
    (epsilon : α := TorchLean.normalizationEpsilon) (order : Tensor.ReduceOrder := .leftFold) :
    Tensor α s :=
  reshape (Normalization.normalizedFibers (reshape x _ (s.size_groupedView dim hGroups))
      (s.groupAxes dim groups) false (reshape gamma _ (s.size_groupChannelAxes dim hGroups))
      (reshape beta _ (s.size_groupChannelAxes dim hGroups))
      (Shape.broadcastDims_selectAxes _ _) (Shape.broadcastDims_selectAxes _ _) epsilon order) s
    (s.size_groupedView dim hGroups).symm

end TorchLean

/-! ## Layer normalization over a suffix as rows of a matrix -/

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-- The axes of a matrix from axis one on are its column axis. -/
private theorem axesFrom_pair (m n : Nat) :
    Shape.axesFrom [m, n] 1 = [⟨1, Nat.one_lt_two⟩] :=
  rfl

variable [Context α]

/-- Over `dims`, the two-pass population variance in `order` is the mean in `order` of the squared
deviations from the mean, the mean broadcast back along the kept axes: the same sums and divisions
in the same order. -/
theorem var_unscaled_eq_mean_centered_mul_self (x : Tensor α s) (dims : List (Fin s.rank))
    (order : ReduceOrder) :
    var x dims false (correction := 0) order (rescale := false) =
      mean ((x - broadcast (s := s.eraseAxes dims) (mean x dims false order) s (s.keptAxis dims)
          (s.broadcastDims_eraseAxes dims)) *
        (x - broadcast (s := s.eraseAxes dims) (mean x dims false order) s (s.keptAxis dims)
          (s.broadcastDims_eraseAxes dims))) dims false order := by
  apply Tensor.ext
  intro o
  simp only [var_unscaled_apply, mean, Tensor.map_apply, reduce_sum_apply_eq_fold order, mul_def,
    sub_def, zipWith_apply, broadcast_keptAxis_apply, keptCoord_reduceSource]
  rfl

/-- An entry of a detached tensor is the entry with its differentiation metadata cleared. -/
theorem detach_apply (x : Tensor α s) (c : s.Coord) : detach x c = Context.detach (x c) := by
  unfold detach Context.detach
  rcases (Algebraic.detach? (α := α)) with _ | clear
  · rfl
  · simp only [Tensor.map_apply]

/-- One entry of `Normalization.normalizedFibers` for the fiber `value` of `n` entries: `xc` less
the mean of `value`, divided by the scale of the centered fiber and by the root of `v` plus the
scaled `epsilon`, then scaled by `g` and shifted by `b`, for `v` the mean of the squared scaled
entries, recentered first when `recenter` (the population variance of layer normalization). Where
the quotient is not finite and the scale is not finite either, the quotient is that of the same
computation on `value` and `xc` divided by `p = 2 ^ (Nat.log2 n + 2)`, with
`r = sqrt |epsilon| / p`, the larger of `r` and the largest centered entry as the scale, and
`(r / scale) ^ 2` with the sign of `epsilon` in place of the scaled `epsilon`, where that is finite
(`Context.orFinite`). The sums add in `order`. -/
def normalizedEntry (n : Nat) (value : Fin n → α) (xc g b epsilon : α)
    (order : ReduceOrder := .leftFold) (recenter : Bool := true) : α :=
  let meanOf := fun value : Fin n → α =>
    Algebraic.divNat (order.fold n (· + ·) 0 value) (if n = 0 then 1 else n)
  let scaleOf := fun (value : Fin n → α) (mean regularizer : α) =>
    let largest := if h : 0 < n then
        (List.finRange (n - 1)).foldl
          (fun acc (i : Fin (n - 1)) => Context.maximum acc
            (Algebraic.abs (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩ - mean)))
          (Algebraic.abs (value ⟨0, h⟩ - mean))
      else 0
    Context.detach
      (Context.maximum largest (MathFunctions.sqrt (Max.max (Algebraic.abs regularizer) 0)))
  let entry := fun (value : Fin n → α) (xc mean scale stabilizer : α) =>
    let scaledMean := Algebraic.divNat (order.fold n (· + ·) 0 fun i => (value i - mean) / scale)
      (if n = 0 then 1 else n)
    let variance := if recenter then
        Algebraic.divNat (order.fold n (· + ·) 0 fun i =>
            let difference := (value i - mean) / scale - scaledMean
            difference * difference)
          (if n = 0 then 1 else n - 0)
      else Algebraic.divNat (order.fold n (· + ·) 0 fun i =>
          (value i - mean) / scale * ((value i - mean) / scale)) (if n = 0 then 1 else n)
    (xc - mean) / scale / MathFunctions.sqrt (variance + stabilizer)
  let mean := meanOf value
  let scale := scaleOf value mean epsilon
  let p := 2 ^ (Nat.log2 n + 2)
  let normal := entry value xc mean scale (epsilon / scale / scale)
  Context.orFinite normal (fun _ =>
      if Context.isFinite scale then normal
      else
        let value := fun i => Algebraic.divNat (value i) p
        let mean := meanOf value
        let root := Algebraic.divNat (MathFunctions.sqrt (Max.max (Algebraic.abs epsilon) 0)) p
        let scale := Context.detach (Context.maximum (scaleOf value mean 0) root)
        let ratio := root / scale
        entry value (Algebraic.divNat xc p) mean scale
          (Algebraic.copysign (ratio * ratio) epsilon)) * g + b

/-- An entry of `Normalization.normalizedFibers` is `normalizedEntry` of its fiber, read in the
row-major order of the axes `dims` and counted by any `n` equal to its size, its entry, and `gamma`
and `beta` broadcast to it. -/
theorem Normalization.normalizedFibers_apply {sGamma sBeta : Shape} (x : Tensor α s)
    (dims : List (Fin s.rank)) (recenter : Bool) (gamma : Tensor α sGamma) (beta : Tensor α sBeta)
    {gammaDims : Fin sGamma.rank → Fin s.rank} (hGamma : sGamma.BroadcastDims s gammaDims)
    {betaDims : Fin sBeta.rank → Fin s.rank} (hBeta : sBeta.BroadcastDims s betaDims)
    (epsilon : α) (order : ReduceOrder) {n : Nat} (hn : Shape.size (s.selectAxes dims) = n)
    (c : s.Coord) :
    Normalization.normalizedFibers x dims recenter gamma beta hGamma hBeta epsilon order c =
      normalizedEntry n (fun i => x (s.reduceSource dims false (keptCoord dims c)
          (Shape.Coord.unlinearize (Fin.cast hn.symm i))))
        (x c) (broadcast gamma s gammaDims hGamma c) (broadcast beta s betaDims hBeta c) epsilon
        order recenter := by
  subst hn
  by_cases hpos : ∀ d ∈ dims, 0 < s.extent d
  · -- The statistics are broadcast from their shape `s.reduce dims false`.
    have hstd (y : Tensor α (s.reduce dims false)) :
        broadcast (s := s.reduce dims false) y s (s.keptAxis dims)
          (s.broadcastDims_eraseAxes dims) c = y (keptCoord dims c) :=
      broadcast_keptAxis_apply dims y c
    cases recenter <;>
    simp only [Normalization.normalizedFibers, ↓reduceIte, Bool.false_eq_true, normalizationScale,
      dite_eq_left hpos, add_def, mul_def, zipWith_apply, orFiniteWhere_apply] <;>
    simp only [div_def, sub_def, Tensor.maximum, Tensor.sqrt, zipWith_apply] <;>
    simp only [hstd, broadcast_keptAxis_apply, Tensor.map_apply, zipWith_apply,
      full_apply, var_unscaled_apply, reduce_sum_apply_eq_fold order, reduce_max_apply,
      detach_apply, Tensor.abs, Fin.cast_eq_self, ↓reduceIte, Bool.false_eq_true,
      keptCoord_reduceSource, normalizedEntry, dite_eq_left (Shape.size_selectAxes_pos hpos)]
  · exfalso
    push Not at hpos
    obtain ⟨d, -, hd⟩ := hpos
    exact absurd (Shape.Coord.get c d).isLt (by omega)

/-- An entry of `layerNorm` is `normalizedEntry` of its fiber, entry and parameters. -/
private theorem layerNorm_apply_entry (x : Tensor α s) (dims : List (Fin s.rank))
    (gamma beta : Tensor α (s.selectAxes dims)) (epsilon : α) (order : ReduceOrder)
    (c : s.Coord) :
    layerNorm x dims gamma beta epsilon order c =
      normalizedEntry (Shape.size (s.selectAxes dims))
        (fun i => x (s.reduceSource dims false (keptCoord dims c) (Shape.Coord.unlinearize i)))
        (x c) (gamma (listedCoord dims c)) (beta (listedCoord dims c)) epsilon order := by
  rw [layerNorm, Normalization.normalizedFibers_apply _ _ _ _ _ _ _ _ _ rfl,
    broadcast_listedAxis_apply, broadcast_listedAxis_apply]
  rfl

omit [Storage α] in
/-- `normalizedEntry` depends only on the values it reads. -/
private theorem normalizedEntry_congr {m n : Nat} (h : m = n) {v : Fin m → α} {w : Fin n → α}
    (hv : ∀ i, v i = w (Fin.cast h i)) {xc xc' g g' b b' : α} (hxc : xc = xc') (hg : g = g')
    (hb : b = b') (epsilon : α) (order : ReduceOrder) :
    normalizedEntry m v xc g b epsilon order = normalizedEntry n w xc' g' b' epsilon order := by
  subst h hxc hg hb
  have : v = w := funext fun i => (hv i).trans (by rw [Fin.cast_eq_self])
  rw [this]

/-- Entry `(i, j)` of layer normalization over the last axis of a matrix is `normalizedEntry` of
row `i`, its entry `j` and the parameters at column `j`. -/
theorem get2_layerNorm_eq_normalizedEntry {m n : Nat} (x : Tensor α [m, n])
    (gamma beta : Tensor α [n]) (epsilon : α) (order : ReduceOrder) (i : Fin m) (j : Fin n) :
    get2 (layerNorm x [⟨1, Nat.one_lt_two⟩] gamma beta epsilon order) i j =
      normalizedEntry n (get2 x i) (get2 x i j) (getScalar gamma j) (getScalar beta j)
        epsilon order := by
  have hn : Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) = n := by
    rw [Shape.selectAxes_singleton, Shape.size_eq_prod, List.prod_singleton]
    rfl
  obtain ⟨o, ho⟩ : ∃ o : (Shape.reduce [m, n] [⟨1, Nat.one_lt_two⟩] false).Coord,
      Shape.Coord.index o 0 = i.val :=
    ⟨_, (Shape.Coord.index_cast (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩).symm
      ((i, ()) : Shape.Coord [m]) 0).trans rfl⟩
  have hj : j.val < Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) :=
    lt_of_lt_of_eq j.isLt hn.symm
  have hr : (Shape.Coord.unlinearize ⟨j.val, hj⟩ :
      (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]).Coord) = ((j, ()) : Shape.Coord [n]) :=
    Prod.ext (Fin.ext (Shape.Coord.val_unlinearize_vector _)) rfl
  rw [get2_eq_apply, ← Normalization.reduceSource_row o ho j hj]
  refine (layerNorm_apply_entry x [⟨1, Nat.one_lt_two⟩] gamma beta epsilon order _).trans ?_
  erw [keptCoord_reduceSource, listedCoord_reduceSource]
  refine normalizedEntry_congr hn (fun k => ?_) ?_ ?_ ?_ epsilon order
  · rw [get2_eq_apply]
    exact congrArg x (Normalization.reduceSource_row o ho (Fin.cast hn k) k.isLt)
  · rw [get2_eq_apply, Normalization.reduceSource_row o ho j hj]
  · rw [getScalar_eq_apply]
    exact congrArg gamma hr
  · rw [getScalar_eq_apply]
    exact congrArg beta hr

/-- Layer normalization over the axes from `axis` on is layer normalization along the rows of the
matrix view `[(s.take axis).prod, (s.drop axis).prod]` of `x`, reshaped back to `s`. Both compute
the same operations in the same order. -/
theorem layerNorm_axesFrom_eq_reshape (x : Tensor α s) {axis : Nat} (haxis : axis ≤ s.rank)
    (gamma beta : Tensor α (s.selectAxes (s.axesFrom axis))) (epsilon : α) (order : ReduceOrder)
    (hx : s.size = Shape.size [(s.take axis).prod, (s.drop axis).prod])
    (hg : Shape.size (s.selectAxes (s.axesFrom axis)) = Shape.size [(s.drop axis).prod]) :
    layerNorm x (s.axesFrom axis) gamma beta epsilon order =
      reshape (layerNorm (reshape x _ hx) [⟨1, Nat.one_lt_two⟩]
          (reshape gamma [(s.drop axis).prod] hg) (reshape beta [(s.drop axis).prod] hg)
          epsilon order)
        s hx.symm := by
  apply Tensor.ext
  intro c
  rw [layerNorm_apply_entry, reshape_apply]
  refine Eq.trans ?_ (layerNorm_apply_entry (s := [(s.take axis).prod, (s.drop axis).prod]) _
    [⟨1, Nat.one_lt_two⟩] _ _ epsilon order _).symm
  generalize hc2 : Shape.Coord.unlinearize
    (Fin.cast hx (Shape.Coord.linearize c)) = c2
  have hK2 : (Shape.Coord.linearize c2).val = (Shape.Coord.linearize c).val := by
    rw [← hc2, Shape.Coord.linearize_unlinearize]
    rfl
  have hn : Shape.size (s.selectAxes (s.axesFrom axis)) =
      Shape.size (Shape.selectAxes [(s.take axis).prod, (s.drop axis).prod]
        [⟨1, Nat.one_lt_two⟩]) := by
    rw [Shape.selectAxes_axesFrom haxis, Shape.selectAxes_singleton]
    simp [Shape.size, Shape.extent]
  have F2 : ∀ c' : Shape.Coord [(s.take axis).prod, (s.drop axis).prod],
      (Shape.Coord.linearize c').val =
        (Shape.Coord.linearize (listedCoord (s := [(s.take axis).prod, (s.drop axis).prod])
          [⟨1, Nat.one_lt_two⟩] c')).val +
          Shape.size (Shape.selectAxes [(s.take axis).prod, (s.drop axis).prod]
            [⟨1, Nat.one_lt_two⟩]) *
            (Shape.Coord.linearize (keptCoord (s := [(s.take axis).prod, (s.drop axis).prod])
              [⟨1, Nat.one_lt_two⟩] c')).val := by
    intro c'
    have := linearize_val_split (s := [(s.take axis).prod, (s.drop axis).prod]) (axis := 1)
      (by simp [Shape.rank_eq_length]) c'
    rwa [axesFrom_pair] at this
  have hlt1 := (Shape.Coord.linearize (listedCoord (s.axesFrom axis) c)).isLt
  obtain ⟨hk1, hl1⟩ :=
    (Nat.div_mod_unique (Nat.zero_lt_of_lt hlt1)).2 ⟨(linearize_val_split haxis c).symm, hlt1⟩
  have F2c := F2 c2
  rw [hK2] at F2c
  obtain ⟨hk2, hl2⟩ := (Nat.div_mod_unique (hn ▸ Nat.zero_lt_of_lt hlt1)).2
    ⟨F2c.symm, (Shape.Coord.linearize _).isLt⟩
  refine normalizedEntry_congr hn (fun i => ?_) (reshape_apply_of_val x hx c2 c hK2).symm
    (reshape_apply_of_val gamma hg _ _ ?_).symm (reshape_apply_of_val beta hg _ _ ?_).symm epsilon
    order
  · symm
    apply reshape_apply_of_val
    have e1 := linearize_val_split haxis
      (s.reduceSource (s.axesFrom axis) false (keptCoord (s.axesFrom axis) c)
        (Shape.Coord.unlinearize i))
    rw [listedCoord_reduceSource, keptCoord_reduceSource, Shape.Coord.linearize_unlinearize]
      at e1
    have e2 := F2 (Shape.reduceSource [(s.take axis).prod, (s.drop axis).prod]
      [⟨1, Nat.one_lt_two⟩] false
      (keptCoord (s := [(s.take axis).prod, (s.drop axis).prod]) [⟨1, Nat.one_lt_two⟩] c2)
      (Shape.Coord.unlinearize (Fin.cast hn i)))
    rw [listedCoord_reduceSource, keptCoord_reduceSource, Shape.Coord.linearize_unlinearize]
      at e2
    rw [e1, e2, ← hk1, ← hk2, Fin.val_cast, ← hn]
  · exact hl2.symm.trans (hn ▸ hl1)
  · exact hl2.symm.trans (hn ▸ hl1)

/-- Layer normalization over the trailing axes `normalized` of `x : Tensor α s`,
`s = lead ++ normalized`, is layer normalization along the rows of its matrix view of
`m = lead.size` rows and `n = normalized.size` columns, reshaped back to `s`, with the scale and
bias given on `normalized` and read as vectors of length `n`. This is `Op.layerNorm`'s rule. Both
sides compute the same operations in the same order. -/
theorem layerNorm_trailing_eq_reshape {lead normalized : Shape} {m n : Nat} (hm : m = lead.size)
    (hn : n = normalized.size) (hs : s = lead ++ normalized) (x : Tensor α s)
    {ds : List (Fin s.rank)} (hds : ds.map Fin.val = List.range' lead.length normalized.length)
    (gamma beta : Tensor α normalized) (hg : normalized = s.selectAxes ds) (epsilon : α)
    (order : ReduceOrder) :
    layerNorm x ds (castShape gamma hg) (castShape beta hg) epsilon order =
      reshape (layerNorm (reshape x [m, n] (Shape.size_eq_of_append hm hn hs))
          [⟨1, Nat.one_lt_two⟩] (reshape gamma [n] (Shape.size_eq_vector hn))
          (reshape beta [n] (Shape.size_eq_vector hn)) epsilon order) s
        (Shape.size_eq_of_append hm hn hs).symm := by
  subst hs
  have haxis : lead.length ≤ (lead ++ normalized).rank := by
    simp [Shape.rank_eq_length]
  obtain rfl := Shape.eq_axesFrom_trailing hds
  have key : ∀ {a b : Nat} (ha : a = m) (hb : b = n)
      (hx : (lead ++ normalized).size = Shape.size [a, b])
      (hg' : normalized.size = Shape.size [b]),
      reshape (layerNorm (reshape x [a, b] hx) [⟨1, Nat.one_lt_two⟩] (reshape gamma [b] hg')
          (reshape beta [b] hg') epsilon order) _ hx.symm =
        reshape (layerNorm (reshape x [m, n] (Shape.size_eq_of_append hm hn rfl))
          [⟨1, Nat.one_lt_two⟩] (reshape gamma [n] (Shape.size_eq_vector hn))
          (reshape beta [n] (Shape.size_eq_vector hn)) epsilon order) _
          (Shape.size_eq_of_append hm hn rfl).symm := by
    intro a b ha hb hx hg'
    subst ha hb
    rfl
  rw [layerNorm_axesFrom_eq_reshape x haxis _ _ epsilon order (Shape.size_eq_size_take_drop _ _)
    (Shape.size_selectAxes_axesFrom haxis), reshape_castShape, reshape_castShape]
  refine key ?_ ?_ _ _
  · rw [hm, Shape.size_eq_prod]
    simp
  · rw [hn, Shape.size_eq_prod]
    simp

/-! ## Statistics in an order -/

/-- Under an associative and commutative addition, the normalization of the fibers over `dims` in an
order that covers a fiber is that normalization in the left fold. -/
theorem Normalization.normalizedFibers_eq_leftFold {order : ReduceOrder} {sGamma sBeta : Shape}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (recenter : Bool) (gamma : Tensor α sGamma)
    (beta : Tensor α sBeta) {gammaDims : Fin sGamma.rank → Fin s.rank}
    (hGamma : sGamma.BroadcastDims s gammaDims) {betaDims : Fin sBeta.rank → Fin s.rank}
    (hBeta : sBeta.BroadcastDims s betaDims) (epsilon : α)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    Normalization.normalizedFibers x dims recenter gamma beta hGamma hBeta epsilon order =
      Normalization.normalizedFibers x dims recenter gamma beta hGamma hBeta epsilon .leftFold := by
  simp only [Normalization.normalizedFibers,
    reduce_eq_leftFold .sum hassoc hcomm _ dims false _ hcov,
    var_eq_leftFold hassoc hcomm _ dims false _ _ hcov]

/-- Under an associative and commutative addition, layer normalization in an order that covers the
fiber is layer normalization in the left fold. -/
theorem layerNorm_eq_leftFold {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (gamma beta : Tensor α (s.selectAxes dims))
    (epsilon : α) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    layerNorm x dims gamma beta epsilon order = layerNorm x dims gamma beta epsilon .leftFold :=
  Normalization.normalizedFibers_eq_leftFold hassoc hcomm _ _ _ _ _ _ _ _ hcov

/-- Under an associative and commutative addition, RMS normalization in an order that covers the
fiber is RMS normalization in the left fold. -/
theorem rmsNorm_eq_leftFold {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (gamma : Tensor α (s.selectAxes dims))
    (epsilon : α) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    rmsNorm x dims gamma epsilon order = rmsNorm x dims gamma epsilon .leftFold := by
  simp only [rmsNorm, Normalization.rmsFibers, Normalization.rmsStatistics,
    reduce_eq_leftFold .sum hassoc hcomm _ dims false _ hcov]

/-- Under an associative and commutative addition, batch normalization in an order that covers a
channel is batch normalization in the left fold. -/
theorem batchNorm_eq_leftFold {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dim : Fin s.rank) (gamma beta : Tensor α [s.extent dim])
    (stats : BatchNorm.Stats α (s.extent dim)) (epsilon : α)
    (hcov : order.Covers (Shape.size (s.selectAxes (s.otherAxes [dim])))) :
    batchNorm x dim gamma beta stats epsilon order =
      batchNorm x dim gamma beta stats epsilon .leftFold := by
  cases stats with
  | batch => exact Normalization.normalizedFibers_eq_leftFold hassoc hcomm _ _ _ _ _ _ _ _ hcov
  | running mean var => rfl

/-- Under an associative and commutative addition, group normalization in an order that covers a
group is group normalization in the left fold. -/
theorem groupNorm_eq_leftFold {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dim : Fin s.rank) (groups : Nat) (gamma beta : Tensor α [s.extent dim])
    (hGroups : groups ∣ s.extent dim) (epsilon : α)
    (hcov : order.Covers (s.extent dim / groups * Shape.size (s.drop (dim.val + 1)))) :
    groupNorm x dim groups gamma beta hGroups epsilon order =
      groupNorm x dim groups gamma beta hGroups epsilon .leftFold := by
  have hgroup : order.Covers (Shape.size ((s.groupedView dim groups).selectAxes
      (s.groupAxes dim groups))) := by
    rwa [Shape.size_groupAxes]
  simp only [groupNorm,
    Normalization.normalizedFibers_eq_leftFold hassoc hcomm _ _ _ _ _ _ _ _ hgroup]

end TorchLean.Tensor

/-! ## Batch normalization with running statistics along any axis -/

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- An entry of batch normalization with running statistics normalizes the entry with the
statistics and affine parameters at its index along `dim`: the entry less the mean over the
denominator `BatchNorm.runningStd`, or, where that is not finite, the entry and mean halved over the
denominator halved (`BatchNorm.runningNormalized`), times the scale, plus the bias. -/
theorem batchNorm_running_apply (x : Tensor α s) (dim : Fin s.rank)
    (gamma beta mean var : Tensor α [s.extent dim]) (epsilon : α) (order : ReduceOrder)
    (c : s.Coord) :
    batchNorm x dim gamma beta (.running mean var) epsilon order c =
      Context.orFinite ((x c - mean.getScalar (Shape.Coord.get c dim)) /
          BatchNorm.runningStd (var.getScalar (Shape.Coord.get c dim)) epsilon) (fun _ =>
          (Algebraic.divNat (x c) 2 - Algebraic.divNat (mean.getScalar (Shape.Coord.get c dim)) 2) /
            Algebraic.divNat
              (BatchNorm.runningStd (var.getScalar (Shape.Coord.get c dim)) epsilon) 2) *
        gamma.getScalar (Shape.Coord.get c dim) + beta.getScalar (Shape.Coord.get c dim) := by
  simp only [batchNorm, BatchNorm.runningNormalized, orFinite_apply, add_def, mul_def, div_def,
    sub_def, zipWith_apply, Tensor.map_apply, broadcast_axis_apply, getScalar_eq_apply]

/-- `batchNorm_running_apply` along the outermost axis, with the parameters indexed by its
extent. -/
theorem batchNorm_running_zero_apply {n : Nat} {t : Shape} (x : Tensor α (.dim n t))
    (h : 0 < (Shape.dim n t).rank) (gamma beta mean var : Tensor α [n]) (epsilon : α)
    (order : ReduceOrder) (c : (Shape.dim n t).Coord) :
    batchNorm x ⟨0, h⟩ gamma beta (.running mean var) epsilon order c =
      Context.orFinite ((x c - mean.getScalar c.1) /
          BatchNorm.runningStd (var.getScalar c.1) epsilon) (fun _ =>
          (Algebraic.divNat (x c) 2 - Algebraic.divNat (mean.getScalar c.1) 2) /
            Algebraic.divNat (BatchNorm.runningStd (var.getScalar c.1) epsilon) 2) *
        gamma.getScalar c.1 + beta.getScalar c.1 :=
  batchNorm_running_apply x ⟨0, h⟩ gamma beta mean var epsilon order c

/-- Batch normalization with running statistics, applied by `mapLeading` along the first axis of
every slice, is batch normalization of the whole tensor along the axis after the leading ones. -/
theorem mapLeading_batchNorm_running (leading spatial : Shape) {channels : Nat}
    (gamma beta mean var : Tensor α [channels]) (epsilon : α) (order : ReduceOrder)
    (x : Tensor α (leading ++ (.dim channels spatial))) :
    mapLeading leading (fun sample : Tensor α (.dim channels spatial) =>
        batchNorm sample ⟨0, Shape.zero_lt_rank_dim channels spatial⟩ gamma beta
          (.running mean var) epsilon order) x =
      batchNorm x ⟨leading.rank, Shape.rank_lt_rank_append leading spatial channels⟩
        (castShape gamma (Shape.singleton_eq_extent_concat_dim leading spatial channels))
        (castShape beta (Shape.singleton_eq_extent_concat_dim leading spatial channels))
        (.running (castShape mean (Shape.singleton_eq_extent_concat_dim leading spatial channels))
          (castShape var (Shape.singleton_eq_extent_concat_dim leading spatial channels)))
        epsilon order := by
  apply Tensor.ext
  intro c
  rw [mapLeading_apply]
  dsimp only
  rw [batchNorm_running_zero_apply, batchNorm_running_apply, getScalar_castShape,
    getScalar_castShape, getScalar_castShape, getScalar_castShape, batchSlice_apply,
    Equiv.symm_apply_apply]
  have hindex : (Shape.Coord.appendEquiv leading (Shape.dim channels spatial)
        c).2.1 =
      Fin.cast (Shape.extent_concat_dim leading spatial channels)
        (Shape.Coord.get c ⟨leading.rank, Shape.rank_lt_rank_append leading spatial channels⟩) := by
    apply Fin.ext
    rw [Fin.val_cast, Shape.Coord.val_get, ← Shape.Coord.index_zero, index_appendEquiv_snd,
        Nat.zero_add]
    simp only [Shape.rank_eq_length]
  rw [hindex]

end TorchLean.Tensor

/-! ## The reverse rule of batch normalization with running statistics -/

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- Reverse rule of `Tensor.batchNorm x dim gamma beta (.running mean var) epsilon`, with the
running mean, the running variance and epsilon held fixed. Let `g` be the output gradient and
`spread` the broadcast of a channel vector along `dim`. `std` is the forward's denominator, the
broadcast `BatchNorm.runningStd` of each channel: every input of it is fixed, so it contributes no
derivative factor. `(g * spread gamma) / std` is the input gradient, the product rule's pullback
followed by the quotient rule's, as `Op.mul` and `Op.div` compose. Over every axis but `dim`, the
scale gradient sums `g` times the forward's `BatchNorm.runningNormalized`, `(x - spread mean) / std`
where that is finite, and the bias gradient sums `g`. -/
def BatchNorm.runningBackward (x : Tensor α s) (dim : Fin s.rank)
    (gamma mean var : Tensor α [s.extent dim]) (epsilon : α) (gradOutput : Tensor α s) :
    Gradients α s [s.extent dim] :=
  let spread := fun t : Tensor α [s.extent dim] => broadcast t s _ (s.broadcastDims_axis dim)
  let others := s.otherAxes [dim]
  let std := spread (Tensor.map (BatchNorm.runningStd · epsilon) var)
  { input := (gradOutput * spread gamma) / std
    scale := castShape
      (reduce .sum (gradOutput * BatchNorm.runningNormalized x dim mean var epsilon) others false)
      (Shape.eraseAxes_otherAxes_singleton s dim)
    bias := castShape (reduce .sum gradOutput others false)
      (Shape.eraseAxes_otherAxes_singleton s dim) }

omit [Storage α] in
/-- `BatchNorm.runningStd var epsilon` is `sqrt (var + epsilon)` where that root is finite. -/
theorem BatchNorm.runningStd_eq {var epsilon : α}
    (finite : Context.isFinite (MathFunctions.sqrt (var + epsilon)) = true) :
    BatchNorm.runningStd var epsilon = MathFunctions.sqrt (var + epsilon) :=
  Context.orFinite_eq_self _ finite

/-- The broadcast denominator `BatchNorm.runningStd` of batch normalization with running statistics
is the root of the broadcast variance plus epsilon where that root is finite at every entry. -/
theorem BatchNorm.spread_runningStd_eq (dim : Fin s.rank) (var : Tensor α [s.extent dim])
    (epsilon : α) (finite : ∀ c, Context.isFinite
      ((Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) c) = true) :
    broadcast (Tensor.map (BatchNorm.runningStd · epsilon) var) s _ (s.broadcastDims_axis dim) =
      Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon) := by
  apply Tensor.ext
  intro c
  have h := finite c
  simp only [add_def, zipWith_apply, broadcast_apply, sqrt_apply, full_apply,
    Tensor.map_apply] at h ⊢
  exact BatchNorm.runningStd_eq h

/-- `BatchNorm.runningNormalized` is the centered input divided by the root of the broadcast
variance plus epsilon where that root and that quotient are finite at every entry. -/
theorem BatchNorm.runningNormalized_eq (x : Tensor α s) (dim : Fin s.rank)
    (mean var : Tensor α [s.extent dim]) (epsilon : α)
    (finiteStd : ∀ c, Context.isFinite
      ((Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) c) = true)
    (finite : ∀ c, Context.isFinite (((x - broadcast mean s _ (s.broadcastDims_axis dim)) /
      Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) c) = true) :
    BatchNorm.runningNormalized x dim mean var epsilon =
      (x - broadcast mean s _ (s.broadcastDims_axis dim)) /
        Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon) := by
  simp only [BatchNorm.runningNormalized]
  rw [BatchNorm.spread_runningStd_eq dim var epsilon finiteStd]
  exact Tensor.orFinite_eq_self _ _ finite

/-- The forward of batch normalization with running statistics where the root of the broadcast
variance plus epsilon and the centered input divided by it are finite at every entry: that
quotient times the broadcast scale, plus the broadcast bias, in every order. -/
theorem Tensor.batchNorm_running_eq {order : Tensor.ReduceOrder} (x : Tensor α s)
    (dim : Fin s.rank) (gamma beta mean var : Tensor α [s.extent dim]) (epsilon : α)
    (finiteStd : ∀ c, Context.isFinite
      ((Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) c) = true)
    (finite : ∀ c, Context.isFinite (((x - broadcast mean s _ (s.broadcastDims_axis dim)) /
      Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) c) = true) :
    Tensor.batchNorm x dim gamma beta (.running mean var) epsilon order =
      ((x - broadcast mean s _ (s.broadcastDims_axis dim)) /
          Tensor.sqrt (broadcast var s _ (s.broadcastDims_axis dim) + full s epsilon)) *
        broadcast gamma s _ (s.broadcastDims_axis dim) +
      broadcast beta s _ (s.broadcastDims_axis dim) := by
  simp only [batchNorm]
  rw [BatchNorm.runningNormalized_eq x dim mean var epsilon finiteStd finite]

end TorchLean

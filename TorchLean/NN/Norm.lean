/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional

/-!
# RMS, group and Euclidean normalization programs

Normalization programs built from `Ops`, so they can run eagerly or be recorded in a typed graph.
Spatial dimensions are an arbitrary `Shape`, and the same definitions cover vectors, images,
volumes and higher-rank data.

`nn.functional.rmsNorm` divides each normalized vector by a detached scale before squaring it, as
`Tensor.rmsNorm` does. `nn.functional.groupNorm` normalizes the groups with one `Op.batchNorm` of
their rows, as `Tensor.groupNorm` normalizes them, with its fallback in a group whose scale is not
finite. Instance normalization is `groupNorm` with one group per channel. `Layer.batchNorm`
applies the registered operators, `Op.batchNorm` in training and `Op.batchNormRunning` in
evaluation.
`nn.functional.normalize` divides every fiber along one axis of any shape by its Euclidean norm,
with the same detached scale as `rmsNorm` (`largestMagnitude`).
-/

@[expose] public section


open TorchLean.Shape (rank size size_cons size_nil)

namespace TorchLean
namespace nn.functional

open TorchLean.Tensor Shape
open Ops

/-- Flatten an arbitrary spatial shape while preserving the batch and channel axes. -/
theorem groupNorm.reshape_flat_size {batch channels : Nat} {spatial : Shape} :
    Shape.size (Shape.dim batch (.dim channels spatial)) =
      Shape.size (Shape.dim batch (.dim channels (.dim (Shape.size spatial) .scalar))) := by
  simp

/-- Repeat a channel vector over the batch and flattened spatial axes. -/
def groupNorm.broadcast {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (batch channels spatialSize : Nat)
    (x : Ref (m := m) (α := α) (.dim channels .scalar)) :
    m (Ref (m := m) (α := α)
      (.dim batch (.dim channels (.dim spatialSize .scalar)))) := do
  let acrossSpatial ← Ops.apply (m := m) (α := α)
      (.broadcast (Shape.canBroadcastTo_keepAxis
        (.dim channels (.dim spatialSize .scalar)) 1).dims
        (Shape.canBroadcastTo_keepAxis (.dim channels (.dim spatialSize .scalar))
          1).broadcastDims)
      ((← Ops.apply (m := m) (α := α)
          (.reshape (t := Shape.keepAxis (.dim channels (.dim spatialSize .scalar)) 1)
            (Shape.size_keepAxis (.dim channels (.dim spatialSize .scalar)) 1).symm) (x, ())),
        ())
  Ops.apply (m := m) (α := α)
      (.broadcast
        (Shape.canBroadcastTo_keepAxis (.dim batch (.dim channels (.dim spatialSize .scalar)))
          0).dims (Shape.canBroadcastTo_keepAxis
          (.dim batch (.dim channels (.dim spatialSize .scalar))) 0).broadcastDims)
      ((← Ops.apply (m := m) (α := α)
          (.reshape
            (t := Shape.keepAxis (.dim batch (.dim channels (.dim spatialSize .scalar))) 0)
            (Shape.size_keepAxis (.dim batch (.dim channels (.dim spatialSize .scalar)))
              0).symm) (acrossSpatial, ())), ())

/-- The largest magnitude along `axis`, whose extent is positive: one maximum reduction
(`Op.reduce .max`, IEEE `maximum`) of the magnitudes along `axis`. A fiber with a NaN gives a NaN
and one with an infinite magnitude gives `∞`. Over `ℝ` it equals the magnitudes times their
`topkMask` of one entry, summed, on every fiber (`MoE.sum_mul_topkMaskVec_one`). -/
def largestMagnitude {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (axis : Nat) [Shape.NonemptyAxis axis s]
    (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) (s.eraseIdx axis)) := do
  let magnitude ← Ops.apply .abs (x, ())
  Ref.cast (Shape.reduce_singleton _ ⟨axis, Shape.AxisInBounds.proof⟩) <$>
    Ops.apply (.reduce .max [⟨axis, Shape.AxisInBounds.proof⟩] false fun _ d hd => by
      rw [List.mem_singleton] at hd
      subst hd
      exact Shape.NonemptyAxis.extent_pos inferInstance _) (magnitude, ())

/-- Every fiber of `x` along `dim` divided by its Euclidean norm, or by `eps` where the norm is
smaller: `x / max(‖x‖, eps)`. It is computed as `y / max(‖y‖, eps / c)` with `y = x / c` for the
detached scale `c = max(max_j |x_j|, eps)` (`largestMagnitude`), the same function over `ℝ` for
every positive `c`, which therefore receives no gradient. Every entry of `y` is at most one in
magnitude, so its squares do not overflow, and a fiber whose largest magnitude is at least `eps`
has an entry `±1` in `y`, so its sum of squares is at least one: in binary64 the single coordinate
`2 ^ 600`, whose square overflows, normalizes to `1`. A zero fiber gives zero when `eps` is
positive in `α`; where `eps` is not, as the default `10 ^ -12` rounded to binary16 is `0`, it
gives `0 / 0`, a NaN, as `x / ‖x‖` does. A fiber with a nonfinite entry gives NaNs. Empty tensors
are returned unchanged. The norm is the root of the sum of squares at
`Tensor.SqrtPolicy.clampNegative`, whose pullback at a zero fiber is zero. PyTorch analogue:
`torch.nn.functional.normalize(x, p=2, dim=dim, eps=eps)`. -/
def normalize {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (dim : Fin s.rank)
    (eps : α := ((1 / 10 ^ 12 : ℚ) : α)) : m (Ref (m := m) (α := α) s) := do
  if hsize : s.size = 0 then pure x else
  have : Shape.IsPositive s := ⟨Shape.positive_of_size_pos (Nat.pos_of_ne_zero hsize)⟩
  have : Shape.NonemptyAxis dim s := Shape.nonemptyAxis_of_lt_rank dim.isLt
  have : Shape.BroadcastTo (Shape.keepAxis s dim) s := ⟨Shape.canBroadcastTo_keepAxis s dim⟩
  let spread := fun (v : Ref (m := m) (α := α) (s.eraseIdx dim)) => do
    let v ← Ops.apply (m := m) (α := α)
      (.reshape (s := s.eraseIdx dim) (t := Shape.keepAxis s dim)
        (Shape.size_keepAxis s dim).symm) (v, ())
    broadcastTo (m := m) (α := α) (s := Shape.keepAxis s dim) (t := s) v
  let largest ← largestMagnitude (m := m) (α := α) (s := s) dim x
  let floor ← full (m := m) (α := α) (s.eraseIdx dim) eps
  let scale ← Ops.apply (m := m) (α := α) (.maximum (s := s.eraseIdx dim)) (largest, floor, ())
  let scale ← Ops.apply (m := m) (α := α) (.detach (s := s.eraseIdx dim)) (scale, ())
  let scaled ← Ops.apply (m := m) (α := α) (.div (s := s) .none) (x, ← spread scale, ())
  let squares ← square (m := m) (α := α) scaled
  let sums ← Ref.cast (Shape.reduce_singleton s dim) <$>
    functional.sum (m := m) (α := α) squares (some [dim])
  let norms ← Ops.apply (m := m) (α := α) (.sqrt (s := s.eraseIdx dim) .clampNegative) (sums, ())
  let relativeFloor ← Ops.apply (m := m) (α := α) (.div (s := s.eraseIdx dim) .none)
    (floor, scale, ())
  let norms ← Ops.apply (m := m) (α := α) (.maximum (s := s.eraseIdx dim))
    (norms, relativeFloor, ())
  Ops.apply (m := m) (α := α) (.div (s := s) .none) (scaled, ← spread norms, ())

/-- Normalize final-axis vectors by their root mean square after scaling both the input and its
regularizer. The selected scale is detached because it cancels from the real function. The tape
differentiates this graph, which adds the mean square and the regularizer in one rounded `add`, so
where that sum absorbs the regularizer the gradient loses the regularizer's term, which
`RMSNorm.backward` keeps: in binary32 the row `[1]` at `eps = 2^-24` along the seed `2^24` has the
gradient `0`, where the derivative is about `1`. -/
def rmsNorm.normalize {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leading : Shape} {width : Nat} (hWidth : 0 < width)
    (x : Ref (m := m) (α := α) (leading ++ [width]))
    (eps : Ref (m := m) (α := α) .scalar) :
    m (Ref (m := m) (α := α) (leading ++ [width])) := by
  by_cases hLeading : Shape.size leading = 0
  · exact Ops.const (Tensor.zeros (leading ++ [width]))
  · exact do
      let s := leading ++ [width]
      let _ : Shape.IsPositive s := ⟨Shape.positive_of_size_pos (by
        simpa [s, Shape.size_append_singleton] using
          Nat.mul_pos (Nat.pos_of_ne_zero hLeading) hWidth)⟩
      let axis := s.rank - 1
      let _ : Shape.NonemptyAxis axis s :=
        Shape.nonemptyAxis_of_lt_rank (by simp [axis, s])
      let reduced := s.eraseIdx axis
      let largest ← largestMagnitude axis x
      let eps ← Ops.apply
          (.broadcast (Shape.scalar_canBroadcastTo reduced).dims
            (Shape.scalar_canBroadcastTo reduced).broadcastDims) (eps, ())
      let epsilonScale ← Ops.apply (.sqrt .clampNegative)
          ((← Ops.apply .abs (eps, ())), ())
      let scale ← Ops.apply .detach
          ((← Ops.apply .maximum (largest, epsilonScale, ())), ())
      let expanded ← Ops.apply
          (.broadcast (Shape.canBroadcastTo_keepAxis s axis).dims
            (Shape.canBroadcastTo_keepAxis s axis).broadcastDims)
          ((← Ops.apply
              (.reshape (t := Shape.keepAxis s axis) (Shape.size_keepAxis s axis).symm)
              (scale, ())), ())
      let scaled ← Ops.apply (.div .none) (x, expanded, ())
      let squares ← Ops.apply .mul (scaled, scaled, ())
      let meanSquare ←
          (Ref.cast
            (Shape.reduce_singleton _ ⟨axis, Shape.AxisInBounds.proof⟩) <$>
            Ops.apply (.mean [⟨axis, Shape.AxisInBounds.proof⟩] false) (squares, ()))
      let regularizer ← Ops.apply (.div .none)
          ((← Ops.apply (.div .none) (eps, scale, ())), scale, ())
      let denominator ← Ops.apply (.sqrt .unclamped)
          ((← Ops.apply .add (meanSquare, regularizer, ())), ())
      let denominator ← Ops.apply
          (.broadcast (Shape.canBroadcastTo_keepAxis s axis).dims
            (Shape.canBroadcastTo_keepAxis s axis).broadcastDims)
          ((← Ops.apply
              (.reshape (t := Shape.keepAxis s axis) (Shape.size_keepAxis s axis).symm)
              (denominator, ())), ())
      Ops.apply (.div .none) (scaled, denominator, ())

/-- `x` at a shape `t` of its size: `x` itself where `t` is its shape, else its `Op.reshape`. -/
def rmsNorm.view {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s t : Shape} (h : s.size = t.size) (x : Ref (m := m) (α := α) s) :
    m (Ref (m := m) (α := α) t) :=
  if hst : s = t then pure (Ref.cast hst x) else Ops.apply (m := m) (α := α) (.reshape h) (x, ())

/--
Normalize each vector over the trailing axes `normalized` by its root mean square, then apply
`weight`: `Tensor.rmsNorm` over those axes, PyTorch's `F.rms_norm(x, normalized, weight)`.

For each leading index, the entries over `normalized` are divided by `sqrt(meanSq + ε)`, where
`meanSq = mean(x * x)`. Before squaring, the input and epsilon are scaled together to keep large or
small finite squares in range. `weight` has shape `normalized` and is broadcast across leading
axes. The reduction and its gradients are subject to the chosen scalar's finite range, and each
operation rounds separately. For nonfinite inputs the NaN pattern can differ from that of the
unscaled formula.

Every extent is allowed. An empty input gives the empty tensor of its shape, returned before the
reduction is constructed. Otherwise the input is normalized as one final axis of
`normalized.size` entries and viewed back.
-/
def rmsNorm {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leading normalized : Shape}
    (x : Ref (m := m) (α := α) (leading ++ normalized))
    (weight : Ref (m := m) (α := α) normalized)
    (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) (leading ++ normalized)) := by
  by_cases hEmpty : Shape.size leading = 0 ∨ Shape.size normalized = 0
  · exact Ops.const (m := m) (α := α) (s := leading ++ normalized)
      (Tensor.full (leading ++ normalized) (0 : α))
  · exact do
      let s := leading ++ normalized
      have hsize : s.size = (leading ++ [normalized.size]).size :=
        Shape.size_append_eq_size_append_singleton leading normalized
      let epsT ← Ops.const (Tensor.scalar eps)
      let y ← rmsNorm.normalize (Nat.pos_of_ne_zero fun h => hEmpty (.inr h))
        (← rmsNorm.view hsize x) epsT
      let y ← rmsNorm.view hsize.symm y
      let cb := Shape.canBroadcastTo_concat_right leading normalized
      let weightB ← Ops.apply (m := m) (α := α)
        (.broadcast cb.dims cb.broadcastDims) (weight, ())
      Ops.apply (m := m) (α := α) (.mul (s := s)) (y, weightB, ())

/--
Normalize equal, contiguous channel groups independently within each sample.

The input is viewed as `[batch * groups, channels / groups * spatial.size]`, one row for each
group of a sample, and the rows are normalized by one `Op.batchNorm` along the first axis, whose
rule normalizes them as `Tensor.groupNorm` normalizes the groups along axis 1
(`Normalization.normalizedFibers` without recentering): each group less its mean is divided by the
detached scale `max(largest magnitude, sqrt |ε|)`, then by `sqrt(meanSq + ε / scale / scale)`, and
in a group whose scale is not finite an entry that is not finite is that of the same steps on the
group divided by a power of two, where that is finite. The operator's scale is one and its bias
`-0`, the identity of IEEE addition, so its output is the normalized entries exactly. The channel
axis is then restored and `weight` and `bias`, which each have one entry per channel, are applied.
Instance normalization is the case `groups = channels`. Every extent is allowed, as `Op.batchNorm`
allows it.
-/
def groupNorm {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch channels groups : Nat} {spatial : Shape}
    (hDiv : channels % groups = 0)
    (x : Ref (m := m) (α := α) (.dim batch (.dim channels spatial)))
    (weight bias : Ref (m := m) (α := α) (.dim channels .scalar))
    (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) (.dim batch (.dim channels spatial))) := do
  let spatialSize := Shape.size spatial
  let inputShape : Shape := .dim batch (.dim channels spatial)
  let groupedShape : Shape := [batch * groups, channels / groups * spatialSize]
  let flatShape : Shape := .dim batch (.dim channels (.dim spatialSize .scalar))
  have hGrouped : Shape.size inputShape = Shape.size groupedShape := by
    simp only [inputShape, groupedShape, Shape.size_cons, Shape.size_nil, Nat.mul_one]
    conv_lhs => rw [← Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hDiv)]
    simp only [spatialSize, Nat.mul_assoc]
  let xGrouped ← Ops.apply (m := m) (α := α)
      (.reshape (s := inputShape) (t := groupedShape) hGrouped) (x, ())
  let unit ← full (m := m) (α := α) [batch * groups] 1
  let identity ← full (m := m) (α := α) [batch * groups] (-0 : α)
  let normalized ← Ops.apply (m := m) (α := α)
      (.batchNorm (s := groupedShape) ⟨0, by simp [groupedShape]⟩)
      (xGrouped, unit, identity,
        .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar eps)), ())
  let yFlat ← Ops.apply (m := m) (α := α)
      (.reshape (s := groupedShape) (t := flatShape)
        (hGrouped.symm.trans groupNorm.reshape_flat_size)) (normalized, ())
  let weightB ← groupNorm.broadcast
    (m := m) (α := α) batch channels spatialSize weight
  let biasB ← groupNorm.broadcast
    (m := m) (α := α) batch channels spatialSize bias
  let yFlat ← Ops.apply (m := m) (α := α) (.add (s := flatShape))
      ((← Ops.apply (m := m) (α := α) (.mul (s := flatShape))
          (yFlat, weightB, ())), biasB, ())
  Ops.apply (m := m) (α := α)
      (.reshape (s := flatShape) (t := inputShape)
        (groupNorm.reshape_flat_size (batch := batch) (channels := channels)
      (spatial := spatial)).symm) (yFlat, ())

end nn.functional
end TorchLean

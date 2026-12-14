/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Norm

/-!
# Normalization Layers

The normalization layers package normalization programs with their learned parameters and, for
BatchNorm, its running statistics. LayerNorm and RMSNorm normalize over trailing axes `normalized`,
PyTorch's `normalized_shape`. BatchNorm and GroupNorm take inputs of shape
`[batch, channels, ...spatial]`, where `spatial` can describe a sequence, image, volume, or any
other collection of spatial axes. GroupNorm with one group per channel is instance normalization.

Each constructor accepts a positive `eps`, added under the square root. It is stored as a rational
and cast with the scalar type's rational cast once the forward program fixes its scalar type, so
the same configuration serves real-valued specifications and floating-point execution. `Float`,
`Float32` and the configured binary formats round the exact fraction once, and the result can
underflow or overflow. Floating-point execution needs a converted epsilon that is positive and
finite, and the static configuration check enforces only the positivity of the rational input.
In tiny formats the default can round to zero. Neither eager execution nor typed-graph lowering
substitutes `Algebraic.defaultEpsilon`, so a constant LayerNorm input can then produce NaNs.
Pass an `eps` whose converted value is positive and finite before lowering the model.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean

namespace BatchNorm

open Ops

/--
The running statistics after a training step of batch normalization along `dim`, computed with the
operators of the interpreter that runs the step, so on the device of a CUDA session. The channel
axis is moved first and each channel's entries form one row, in row-major order of the other axes
(`nn.Layer.axisFirst`, `Op.reshape`), the layout of `BatchNorm.toChannelFirst`. The batch statistics
of a channel are the mean `μ` of its row (`Op.mean` along the row) and the population variance, the
mean of `(x - μ) ^ 2` along it (`Op.broadcast`, `Op.sub`, `Op.square`, `Op.mean`), the two-pass
value of `Tensor.var` at `correction := 0`. Where these values are not finite, as where the sum of a
row in a narrow format overflows although its mean does not, or its squares overflow although its
variance does not, they are computed again from the row scaled by its largest magnitude
`c = max |x|` (`Op.abs`, `Op.reduce .max`, `Op.div`), as `Tensor.var` retries on scaled entries:
with `y = x / c`, whose entries are at most `1` in magnitude, the mean `mean y * c` and the variance
`mean ((y - mean y) ^ 2) * c * c` (`Op.mul`), each chosen entrywise where the plain value is not
finite and `c` is (`Op.isFinite`, `Op.select`), so a row whose plain values are finite keeps their
bits, and so does a row with an infinite or NaN entry. The two agree over the reals; a row without
positions keeps the plain values. An interpreter with the step `Ops.rescaledMoments?` takes the
retry itself: the eager CUDA session runs it as one kernel on the device
(`LibTorch.Buffer.rescaledMoments`), the same operations in the same order with row sums that are
left folds, and copies the rows whose plain values are finite. For `sampleCount > 1` the variance is
multiplied by `n / (n - 1)`, the exact ratio cast once into the scalar, at most `2` and so finite
where a cast of `n` itself could overflow (`Op.scale`); with fewer than two samples there is no
unbiased estimate and the biased value is kept. Each running statistic becomes
`(1 - momentum) * running + momentum * batch` (`Op.scale`, `Op.add`), and at momentum `0` it is
`running` and at `1` it is `batch`, with no arithmetic, so a NaN or an infinity in the statistic of
weight zero does not reach the result and a signed zero is kept. Over the reals the batch
statistics are those the forward normalizes with.
-/
def runningStatistics {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {s : Shape}
    (x : Ref (m := m) (α := α) s) (dim : Fin s.rank) (sampleCount : Nat)
    (runningMean runningVariance : Ref (m := m) (α := α) [s.extent dim]) (momentum : α) :
    m (Ref (m := m) (α := α) [s.extent dim] × Ref (m := m) (α := α) [s.extent dim]) := do
  let rowShape : Shape := [s.extent dim, Shape.size (s.eraseIdx dim)]
  let along : List (Fin rowShape.rank) := rowShape.otherAxes [⟨0, by simp [rowShape]⟩]
  let channels : rowShape.reduce along false = [s.extent dim] :=
    Shape.eraseAxes_otherAxes_singleton rowShape ⟨0, by simp [rowShape]⟩
  let scale (y : Ref (m := m) (α := α) [s.extent dim]) (c : α) :=
    Ops.apply (m := m) (α := α) (.scale (s := [s.extent dim]))
      (y, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar c)), ())
  let average (running batch : Ref (m := m) (α := α) [s.extent dim]) :
      m (Ref (m := m) (α := α) [s.extent dim]) :=
    if momentum == 0 then pure running
    else if momentum == 1 then pure batch
    else do
      let kept ← scale running ((1 : α) - momentum)
      let added ← scale batch momentum
      Ops.apply (m := m) (α := α) (.add (s := [s.extent dim])) (kept, added, ())
  let channelFirst ← nn.Layer.axisFirst (m := m) (α := α) x dim
  let rows ← Ops.apply (m := m) (α := α)
    (.reshape (s := s.extent dim :: s.eraseIdx dim) (t := rowShape)
      (by simp only [rowShape, Shape.size_cons, Shape.size_nil, Nat.mul_one]))
    (channelFirst, ())
  let mean ← Ref.cast channels <$>
    Ops.apply (m := m) (α := α) (.mean (s := rowShape) along false) (rows, ())
  let spread ← Ops.apply (m := m) (α := α)
    (.broadcast (s := [s.extent dim]) (t := rowShape) (fun _ => ⟨0, by simp [rowShape]⟩)
      (rowShape.broadcastDims_axis ⟨0, by simp [rowShape]⟩)) (mean, ())
  let centered ← Ops.apply (m := m) (α := α) (.sub (s := rowShape)) (rows, spread, ())
  let squared ← Ops.apply (m := m) (α := α) (.square (s := rowShape)) (centered, ())
  let twoPass ← Ref.cast channels <$>
    Ops.apply (m := m) (α := α) (.mean (s := rowShape) along false) (squared, ())
  let retried ← match Ops.rescaledMoments? (m := m) (α := α) with
    | some retry =>
      if 0 < Shape.size (s.eraseIdx dim) then
        retry (c := s.extent dim) (n := Shape.size (s.eraseIdx dim)) rows mean twoPass
      else pure none
    | none => pure none
  let (batchMean, variance) ← match retried with
    | some statistics => pure statistics
    | none =>
      if hpos : 0 < Shape.size (s.eraseIdx dim) then do
        let nonempty : ∀ d ∈ along, 0 < rowShape.extent d := fun d hd => by
          obtain ⟨d, hd'⟩ := d
          have hne : d ≠ 0 := fun h => by subst h; simp [along] at hd
          have hlt : d < 2 := by simpa [rowShape] using hd'
          obtain rfl : d = 1 := by omega
          simpa [rowShape, Shape.extent] using hpos
        let broadcastRow (y : Ref (m := m) (α := α) [s.extent dim]) :=
          Ops.apply (m := m) (α := α)
            (.broadcast (s := [s.extent dim]) (t := rowShape) (fun _ => ⟨0, by simp [rowShape]⟩)
              (rowShape.broadcastDims_axis ⟨0, by simp [rowShape]⟩)) (y, ())
        let magnitude ← Ops.apply (m := m) (α := α) (.abs (s := rowShape)) (rows, ())
        let largest ← Ref.cast channels <$> Ops.apply (m := m) (α := α)
          (.reduce (s := rowShape) .max along false fun _ => nonempty) (magnitude, ())
        let scaled ← Ops.apply (m := m) (α := α) (.div (s := rowShape) .none)
          (rows, ← broadcastRow largest, ())
        let meanScaled ← Ref.cast channels <$>
          Ops.apply (m := m) (α := α) (.mean (s := rowShape) along false) (scaled, ())
        let centeredScaled ← Ops.apply (m := m) (α := α) (.sub (s := rowShape))
          (scaled, ← broadcastRow meanScaled, ())
        let squaredScaled ← Ops.apply (m := m) (α := α) (.square (s := rowShape))
          (centeredScaled, ())
        let varianceScaled ← Ref.cast channels <$>
          Ops.apply (m := m) (α := α) (.mean (s := rowShape) along false) (squaredScaled, ())
        let times (y : Ref (m := m) (α := α) [s.extent dim]) :=
          Ops.apply (m := m) (α := α) (.mul (s := [s.extent dim])) (y, largest, ())
        let rescaledMean ← times meanScaled
        let rescaled ← times (← times varianceScaled)
        let pick (finite : Ref (m := m) (α := α) [s.extent dim]) (kept other :
            Ref (m := m) (α := α) [s.extent dim]) : m (Ref (m := m) (α := α) [s.extent dim]) := do
          let (flags, ()) ← Ops.applyAll (m := m) (α := α) (.isFinite (s := [s.extent dim]))
            (.ref finite, ())
          Ops.apply (m := m) (α := α) (.select (s := [s.extent dim])) (flags, kept, other, ())
        -- A row with an infinite or NaN entry (`largest` not finite) keeps its plain values.
        let again (plain other : Ref (m := m) (α := α) [s.extent dim]) :
            m (Ref (m := m) (α := α) [s.extent dim]) := do
          pick plain plain (← pick largest other plain)
        pure (← again mean rescaledMean, ← again twoPass rescaled)
      else pure (mean, twoPass)
  let unbiased ←
    if sampleCount > 1 then scale variance ((sampleCount / (sampleCount - 1 : Nat) : Rat) : α)
    else pure variance
  pure (← average runningMean batchMean, ← average runningVariance unbiased)

end BatchNorm

namespace nn.Layer

open TorchLean.Tensor
open Ops

/--
Require a positive epsilon before constructing runtime state.

A constant input has zero variance, and adding `eps` under the square root gives that input a
positive denominator in the real-valued normalization formula.
-/
def validateEpsilon (kind : String) (eps : Rat) : Except String Unit :=
  if eps > 0 then pure () else .error s!"{kind}: epsilon must be positive"

/--
Build a layer around a normalization program that expects scale, bias, and input references.

With `affine := true`, the scale starts at one and the optional bias starts at zero. Setting
`bias := false` leaves only the scale in model state, and setting `affine := false` leaves neither
parameter. The forward program supplies constant ones and zeros for the omitted arguments, each
one scalar broadcast on the backend (`functional.full`), so one normalization program serves all
three configurations, eager or recorded in a typed graph.
-/
def affineNormalization (kind : String) (shape parameterShape : Shape)
    (affine bias : Bool) (validateConfig : Except String Unit)
    (normalize : ∀ {α : Type}, [Storage α] → [Context α] →
      Program α [parameterShape, parameterShape, shape] shape) : Layer shape shape :=
  if affine then
    if bias then
      { kind
        stateShapes := [parameterShape, parameterShape]
        init := .cons (.scheme .ones) (.cons (.scheme .zeros) .nil)
        validateConfig
        forward := fun _ => normalize }
    else
      { kind
        stateShapes := [parameterShape]
        init := .cons (.scheme .ones) .nil
        validateConfig
        forward := fun _ {α} _ _ {m} _ _ weight input =>
          show m (Ref (m := m) (α := α) shape) from do
            let bias ← functional.full (m := m) (α := α) parameterShape 0
            normalize (α := α) (m := m) weight bias input }
  else
    { kind
      stateShapes := []
      init := .nil
      validateConfig
      forward := fun _ {α} _ _ {m} _ _ input =>
        show m (Ref (m := m) (α := α) shape) from do
          let weight ← functional.full (m := m) (α := α) parameterShape 1
          let bias ← functional.full (m := m) (α := α) parameterShape 0
          normalize (α := α) (m := m) weight bias input }

/--
Layer normalization over the trailing axes `normalized`.

For an input of shape `[batch, tokens, width]` and `normalized := [width]`, each `(batch, token)`
position has its own mean and variance over the `width` entries; with `normalized := [tokens,
width]`, each sample has one over its `tokens * width` entries. The layer subtracts that mean,
divides by `sqrt(variance + eps)` and then applies the learned scale and bias. The variance divides
by `normalized.size`.

Scale and bias each have shape `normalized` and are shared across the leading axes. The scale
starts at one and the bias at zero. Setting `bias := false` keeps only the scale, and setting
`affine := false` removes both parameters. Training and evaluation use the same input statistics.
PyTorch analogue: `torch.nn.LayerNorm(normalized)`.
-/
def layerNorm
    (leading normalized : Shape) (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Layer (leading ++ normalized) (leading ++ normalized) :=
  affineNormalization "LayerNorm" (leading ++ normalized) normalized affine bias
    (validateEpsilon "LayerNorm" eps)
    (fun {α} _ _ {m} _ _ weight bias input =>
      functional.layerNorm (m := m) (α := α)
        (leading := leading) (normalized := normalized) input weight bias
        (eps := (eps : α)))

/--
Root-mean-square normalization over the trailing axes `normalized`.

Each vector over `normalized` is divided by `sqrt(mean(x * x) + eps)` and multiplied by a learned
scale of shape `normalized`. RMSNorm squares the entries themselves and subtracts no mean, and its
only learned parameter is the scale. PyTorch analogue: `torch.nn.RMSNorm(normalized)`.

The scale starts at one. Setting `affine := false` removes it from model state and uses a constant
scale of one. The default `eps` is `1e-5` for every scalar type. Pass a different value to match a
model that uses another epsilon.
-/
def rmsNorm
    (leading normalized : Shape) (eps : Rat := 1e-5) (affine : Bool := true) :
    Layer (leading ++ normalized) (leading ++ normalized) :=
  if affine then
    { kind := "RMSNorm"
      stateShapes := [normalized]
      init := .cons (.scheme .ones) .nil
      validateConfig := validateEpsilon "RMSNorm" eps
      forward := fun _ {α} _ _ {m} _ _ weight input =>
        nn.functional.rmsNorm (m := m) (α := α)
          (leading := leading) (normalized := normalized) input weight (eps := (eps : α)) }
  else
    { kind := "RMSNorm"
      stateShapes := []
      init := .nil
      validateConfig := validateEpsilon "RMSNorm" eps
      forward := fun _ {α} _ _ {m} _ _ input =>
        show m (Ref (m := m) (α := α) (leading ++ normalized)) from do
          let weight ← functional.full (m := m) (α := α) normalized 1
          nn.functional.rmsNorm (m := m) (α := α)
            (leading := leading) (normalized := normalized) input weight (eps := (eps : α)) }

/--
Batch normalization over a batch, channel axis, and arbitrary spatial shape.

Training applies `Op.batchNorm` along axis 1: each channel is normalized with the mean and the
population variance of its entries over the batch and every spatial position (`Tensor.batchNorm`
with batch statistics), then scaled and shifted. Evaluation applies `Op.batchNormRunning` along
axis 1 with the stored statistics, which it reads as frozen inputs and leaves unchanged.

A training step updates the running statistics with
`next = (1 - momentum) * running + momentum * batch`, which keeps `running` at momentum `0` and
takes `batch` at momentum `1`. The update is a program of the
interpreter that runs the step (`BatchNorm.runningStatistics`), so an eager CUDA session computes
it on the device; the momentum is read on the host (the update's `read`), where the eager runtime
keeps the momentum's value between steps. The batch mean and variance are the mean and
the two-pass population variance of each channel over the other axes: over the reals, the
statistics the forward normalizes with. At a float they differ: the forward divides each centered
channel by its scale before squaring it, while the update squares the unscaled deviations. The
running variance uses the unbiased estimate when there is more than one sample, and the finite
biased value for a single sample.

Model state contains scale, bias, running mean, running variance, and momentum in that order.
Only scale and bias receive gradients. Scale and running variance start at one, and bias and
running mean start at zero. The configuration check requires a positive `eps` and a finite
`momentum` in `[0, 1]`. A training step reads the momentum from the state, which a supplied or
loaded state sets, and throws where that value is not finite or not in `[0, 1]`. The layer takes
every extent, as `Op.batchNorm` does. A training step over no sample, where `batch` or the spatial
size is zero, has no statistics to observe and returns its state unchanged
(`batchNorm_bufferEffect_of_empty`);
`Sequential.batchNorm` rejects an empty batch, channel axis or spatial shape.
-/
def batchNorm
    (batch channels : Nat) (spatial : Shape)
    (momentum : Float := 0.1) (eps : Rat := 1e-5) :
    Layer (.dim batch (.dim channels spatial)) (.dim batch (.dim channels spatial)) :=
  let weightShape : Shape := .dim channels .scalar
  let biasShape : Shape := .dim channels .scalar
  let runningMeanShape : Shape := .dim channels .scalar
  let runningVarianceShape : Shape := .dim channels .scalar
  let momentumShape : Shape := Shape.scalar
  { kind := "BatchNorm"
    stateShapes := [weightShape, biasShape, runningMeanShape, runningVarianceShape, momentumShape]
    init := .cons (.scheme .ones) <| .cons (.scheme .zeros) <| .cons (.scheme .zeros) <|
      .cons (.scheme .ones) <| .cons (.tensor (Tensor.scalar momentum)) .nil
    roles := .cons .trainable <| .cons .trainable <| .cons .buffer <| .cons .buffer <|
      .cons .buffer .nil
    validateConfig := do
      validateEpsilon "BatchNorm" eps
      unless momentum.isFinite do
        throw "BatchNorm: momentum must be finite"
      unless 0.0 ≤ momentum && momentum ≤ 1.0 do
        throw "BatchNorm: momentum must be between 0 and 1"
    bufferEffect := .afterForward fun {α} _ _ {m} _ _ liftIO read ps x => do
      if batch * Shape.size spatial = 0 then
        return ps
      match ps with
      | .cons weight (.cons bias (.cons runningMean (.cons runningVariance
          (.cons momentumT .nil)))) =>
          let momentum := (← read momentumT).item
          if Algebraic.isNaN momentum || Algebraic.isInf momentum then
            liftIO (throw <| IO.userError "BatchNorm: the state's momentum must be finite")
          if Context.isGreater 0 momentum || Context.isGreater momentum 1 then
            liftIO (throw <| IO.userError "BatchNorm: the state's momentum must be between 0 and 1")
          let (nextMean, nextVariance) ← BatchNorm.runningStatistics (m := m) (α := α)
            (s := .dim batch (.dim channels spatial)) (sampleCount := batch * Shape.size spatial) x
            ⟨1, Nat.succ_lt_succ (Nat.succ_pos _)⟩
            runningMean runningVariance momentum
          pure (.cons weight (.cons bias <| .cons nextMean <|
            .cons nextVariance <| .cons momentumT .nil))
    forward := fun mode {α} _ _ =>
      fun {m} _ _ =>
        fun weight bias runningMean runningVariance _momentum x =>
          let epsilon := Ops.dataConst (m := m) (α := α)
            (Tensor.scalar (eps : α))
          match mode with
          | .train =>
              Ops.apply (m := m) (α := α)
                (.batchNorm (s := .dim batch (.dim channels spatial))
                  ⟨1, Nat.succ_lt_succ (Nat.succ_pos _)⟩)
                (x, weight, bias, .data epsilon, ())
          | .eval =>
              Ops.apply (m := m) (α := α)
                (.batchNormRunning (s := .dim batch (.dim channels spatial))
                  ⟨1, Nat.succ_lt_succ (Nat.succ_pos _)⟩)
                (x, weight, bias, .ref runningMean, .ref runningVariance, .data epsilon, ())
  }

/-- Over no sample, where `batch` or the spatial size is zero, the buffer update of `batchNorm`
returns the state it reads: its running statistics and its momentum are kept, at every scalar and
whatever value the momentum holds. -/
theorem batchNorm_bufferEffect_of_empty {batch channels : Nat} {spatial : Shape}
    (momentum : Float) (eps : Rat) (h : batch * Shape.size spatial = 0) :
    (batchNorm batch channels spatial momentum eps).bufferEffect =
      .afterForward fun _ _ ps _ => pure ps := by
  simp [batchNorm, h]

/--
Group normalization over channel groups and their spatial positions, separately for each sample.

Channels are split into `groups` equal, contiguous groups. For example, six channels with
`groups := 2` form two groups of three channels, and each group's mean and variance cover its three
channels at all their spatial positions. The variance divides by the number of entries in that
group, and `eps` is added before taking its square root. The forward is `nn.functional.groupNorm`,
one `Op.batchNorm` of the groups' rows, which normalizes them as `Tensor.groupNorm` does.

Scale and bias have one entry per channel, shared across samples and spatial positions. Setting
`bias := false` keeps only the scale, and setting `affine := false` removes both parameters.
Training and evaluation use the same input statistics. With `groups := channels` each group is one
channel, normalized over its spatial positions in each sample: instance normalization, which
`nn.instanceNorm` builds. No layer of this file keeps running statistics for it.
-/
def groupNorm
    (batch channels groups : Nat) (spatial : Shape)
    (hDiv : channels % groups = 0) (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Layer (.dim batch (.dim channels spatial)) (.dim batch (.dim channels spatial)) :=
  affineNormalization s!"GroupNorm(groups={groups})"
    (.dim batch (.dim channels spatial)) [channels] affine bias
    (validateEpsilon "GroupNorm" eps)
    (fun {α} _ _ {m} _ _ weight bias input =>
      nn.functional.groupNorm (m := m) (α := α) hDiv input weight bias (eps := (eps : α)))

end nn.Layer
end TorchLean

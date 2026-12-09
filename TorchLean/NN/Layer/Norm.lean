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
parameter. The forward program supplies constant ones and zeros for the omitted arguments, so one
normalization program serves all three configurations, eager or recorded in a typed graph.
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
            let bias ← Ops.const (m := m) (α := α) (Tensor.zeros parameterShape)
            normalize (α := α) (m := m) weight bias input }
  else
    { kind
      stateShapes := []
      init := .nil
      validateConfig
      forward := fun _ {α} _ _ {m} _ _ input =>
        show m (Ref (m := m) (α := α) shape) from do
          let weight ← Ops.const (m := m) (α := α) (Tensor.ones parameterShape)
          let bias ← Ops.const (m := m) (α := α) (Tensor.zeros parameterShape)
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
          let weight ← Ops.const (m := m) (α := α) (Tensor.ones normalized)
          nn.functional.rmsNorm (m := m) (α := α)
            (leading := leading) (normalized := normalized) input weight (eps := (eps : α)) }

/--
Batch normalization over a batch, channel axis, and arbitrary spatial shape.

Training applies `Op.batchNorm` along axis 1: each channel is normalized with the mean and the
population variance of its entries over the batch and every spatial position (`Tensor.batchNorm`
with batch statistics), then scaled and shifted. Evaluation applies `Op.batchNormRunning` along
axis 1 with the stored statistics, which it reads as frozen inputs and leaves unchanged.

A training step updates the running statistics with
`next = (1 - momentum) * running + momentum * batch` (`BatchNorm.updateRunning`, which keeps
`running` at momentum `0` and takes `batch` at momentum `1`). The batch mean and variance are
`Tensor.mean` and `Tensor.var` at `correction := 0` of the same channel-first view over its other
axes: over the reals, the statistics the forward normalizes with. At a float they differ: the
forward divides each centered channel by its scale before squaring it, while `Tensor.var` squares
the unscaled deviations and, where that two-pass value is not finite, recomputes it from the
entries divided by a power of two (`Context.rescale`). The running variance uses the unbiased
estimate when there is more than one sample, and the finite biased value for a single sample.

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
    bufferEffect := .afterForward fun {_α} _ _ ps x => do
      let sampleCount := batch * Shape.size spatial
      if sampleCount = 0 then
        return ps
      match ps with
      | .cons weight (.cons bias (.cons runningMean (.cons runningVariance
          (.cons momentumT .nil)))) =>
          let momentum := momentumT.item
          if Algebraic.isNaN momentum || Algebraic.isInf momentum then
            throw <| IO.userError "BatchNorm: the state's momentum must be finite"
          if Context.isGreater 0 momentum || Context.isGreater momentum 1 then
            throw <| IO.userError "BatchNorm: the state's momentum must be between 0 and 1"
          -- With the channel axis first, each channel's statistics are over the axes after it.
          let channelFirst : Tensor _ (.dim channels (.dim batch spatial)) :=
            BatchNorm.toChannelFirst x ⟨1, Nat.succ_lt_succ (Nat.succ_pos _)⟩
          let others := Shape.otherAxes (.dim channels (.dim batch spatial)) [⟨0, Nat.succ_pos _⟩]
          let hStats := Shape.eraseAxes_otherAxes_singleton (.dim channels (.dim batch spatial))
            ⟨0, Nat.succ_pos _⟩
          let batchMean : Tensor _ [channels] :=
            Tensor.castShape (Tensor.mean channelFirst others false) hStats
          let batchVar : Tensor _ [channels] :=
            Tensor.castShape (Tensor.var channelFirst others false (correction := 0)) hStats
          let runningBatchVar := BatchNorm.unbiasedVariance batchVar sampleCount
          let nextMean := BatchNorm.updateRunning runningMean batchMean momentumT
          let nextVariance := BatchNorm.updateRunning runningVariance runningBatchVar momentumT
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
      .afterForward fun ps _ => pure ps := by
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

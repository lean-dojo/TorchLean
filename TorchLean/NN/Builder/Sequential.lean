/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Indexed
public import TorchLean.NN.Sequential.Leading
public import TorchLean.NN.Builder.Positional
public import TorchLean.NN.Builder.Transformer
public import TorchLean.NN.Layer.Mamba
public import TorchLean.NN.Models.Transformer

/-!
# Layer Implementations

The layer constructors behind the public `nn.*` builders of `TorchLean.NN.Builder`, each taking
its initialization seeds as ordinary arguments. The public builders draw those seeds from
`nn.Builder`, are the only callers outside this file and are the supported way to construct
layers. Some model builders, FNO and `nn.moeMLP` among them, draw seeds with `nn.withSeed` and
build their seeded layers themselves.

The constructors cover leading dimensions (`adaptLeadingShape`, `batchRecurrent`), the recurrent
layers `rnn`, `gru` and `lstm` over a batch shape and `mamba` on one sequence, `sum`, `dropout`,
convolution and `convBlock`, pooling, normalization, `multiheadAttention`, positional encodings,
embeddings and `transformerEncoderLayer`. Their bodies stay exposed so that downstream proofs can
unfold a built model through the public builders.
-/

@[expose] public section

open TorchLean.Shape (size_append)

namespace TorchLean
namespace nn

/-!
## Leading dimensions
-/

/--
Reshape arbitrary leading dimensions into the single outer dimension expected by `layer`.

For an input of shape `leading ++ σ`, the layer receives shape `leading.size :: σ`. Its output is
reshaped from `leading.size :: τ` to `leading ++ τ`. The adapter reuses the layer's parameters and
buffer effect, whose update reads the input reshaped as the layer's.
-/
def Layer.adaptLeadingShape (leading : Shape) {σ τ : Shape}
    (layer : Layer (Shape.dim leading.size σ) (Shape.dim leading.size τ)) :
    Layer (leading ++ σ) (leading ++ τ) :=
  { kind := layer.kind
    stateShapes := layer.stateShapes
    init := layer.init
    roles := layer.roles
    validateConfig := layer.validateConfig
    bufferEffect := layer.bufferEffect.mapUpdate
      fun update {α} _ _ {m} _ _ liftIO read state input => do
        let flattened ← Ops.apply (m := m) (α := α)
          (.reshape (s := leading ++ σ) (t := Shape.dim leading.size σ)
            (by simp [Shape.size_append])) (input, ())
        update liftIO read state flattened
    forward := fun mode {α} _ _ =>
      fun {m} _ _ =>
        CurriedRef.curry
          (Ref := fun shape => Ops.Ref (m := m) (α := α) shape)
          (ss := layer.stateShapes ++ [leading ++ σ])
          (β := m (Ops.Ref (m := m) (α := α) (leading ++ τ)))
          (fun arguments => do
            let (state, input) :=
              TorchLean.Pack.unsnoc
                (F := fun shape =>
                  Ops.Ref (m := m) (α := α) shape)
                (ss := layer.stateShapes) (τ := leading ++ σ) arguments
            let flattenedInput ←
              Ops.apply (m := m) (α := α)
                  (.reshape (s := leading ++ σ) (t := Shape.dim leading.size σ)
                    (by simp [Shape.size_append])) (input, ())
            let flattenedOutput ←
              layer.forwardRef (α := α) (m := m) mode state flattenedInput
            Ops.apply (m := m) (α := α)
                (.reshape (s := Shape.dim leading.size τ) (t := leading ++ τ)
                  (by simp [Shape.size_append])) (flattenedOutput, ())) }

/-- Share a single-sequence recurrent core over every index of `batchShape`, one sequence at a time
(`mapLeading`). Only `Sequential.mamba`, whose step has no leading shape yet, is lifted this way;
`Sequential.rnn`, `gru` and `lstm` take the batch shape themselves and run each time step over the
whole batch. -/
def Sequential.batchRecurrent (batchShape : Shape) {sequenceLength inputWidth hiddenWidth : Nat}
    (core : Sequential [sequenceLength, inputWidth] [sequenceLength, hiddenWidth]) :
    Sequential
      (batchShape ++ [sequenceLength] ++ [inputWidth])
      (batchShape ++ [sequenceLength] ++ [hiddenWidth]) := by
  simpa only [← List.append_cons] using mapLeading batchShape core

/-!
## Recurrent layers
-/

/--
Vanilla RNN layer over a batch-first sequence `batchShape ++ [sequenceLength, inputWidth]`.
Its hidden states are, at every index of `batchShape`,

$$
h_t=\tanh\!\left(W[x_t;h_{t-1}]+b\right),\qquad h_{-1}=0.
$$

The runtime layer `nn.Layer.rnn` unrolls the `sequenceLength` steps into TorchLean operators, each
over the whole batch, so it runs on both the CPU and the CUDA backend.

PyTorch analogy: `torch.nn.RNN(inputWidth, hiddenWidth, nonlinearity="tanh", batch_first=True)`
for `batchShape = [batch]`, a single sequence at the default `batchShape = []`.
-/
def Sequential.rnn (sequenceLength inputWidth hiddenWidth : Nat)
    (weightSeed : Nat := 0) (batchShape : Shape := []) :
    Sequential
      (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  Sequential.fromLayer
    (Layer.rnn
      (sequenceLength := sequenceLength) (inputWidth := inputWidth) (hiddenWidth := hiddenWidth)
      weightSeed batchShape)

/--
GRU layer over a batch-first sequence `batchShape ++ [sequenceLength, inputWidth]` under
`convention`, by default `resetAfter`, the recurrence of `torch.nn.GRU`, which applies the reset
gate after the recurrent product (`nn.Layer.gru`).

The runtime layer unrolls `sequenceLength` steps into TorchLean operators, each over the whole
batch, which run on both backends. Under `resetAfter` its parameters are `weight_ih`, `weight_hh`,
`bias_ih` and `bias_hh` in PyTorch's order and layout. `resetBefore` is Cho et al.'s cell, which
resets the previous hidden state before the recurrent matrix, so PyTorch's GRU checkpoints do not
load into it. The `i`-th weight in state order uses Xavier uniform initialization under the seed
`weightSeeds.getD i 0`, and the biases start at zero.

PyTorch analogy: `torch.nn.GRU(inputWidth, hiddenWidth, batch_first=True)` for
`batchShape = [batch]`, a single sequence at the default `batchShape = []`.
-/
def Sequential.gru (sequenceLength inputWidth hiddenWidth : Nat)
    (convention : GRU.Convention := .resetAfter) (weightSeeds : Array Nat := #[])
    (batchShape : Shape := []) :
    Sequential
      (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  Sequential.fromLayer
    (Layer.gru
      (sequenceLength := sequenceLength) (inputWidth := inputWidth) (hiddenWidth := hiddenWidth)
      convention weightSeeds batchShape)

/--
Trainable selective Mamba layer.

The input has shape `(sequenceLength × inputWidth)` and the output has shape
`(sequenceLength × hiddenWidth)`. Each token passes through a causal depthwise convolution and
produces its own time steps, input coefficients, and readout coefficients for a diagonal state
update. `options` controls the expanded channels, states per channel, and convolution width.
The recurrence is unrolled with differentiable tensor operations.
-/
def Sequential.mamba (sequenceLength inputWidth hiddenWidth : Nat)
    (inputWeightSeed stateWeightSeed gateWeightSeed : Nat := 0)
    (options : Mamba.Options := {}) :
    Sequential
      [sequenceLength, inputWidth]
      [sequenceLength, hiddenWidth] :=
  Sequential.fromLayer
    (Layer.mamba
      (sequenceLength := sequenceLength) (inputWidth := inputWidth) (hiddenWidth := hiddenWidth)
      inputWeightSeed stateWeightSeed gateWeightSeed (options := options))

/--
LSTM layer over a batch-first sequence `batchShape ++ [sequenceLength, inputWidth]`.

The runtime layer `nn.Layer.lstm` unrolls the standard four-gate recurrence from
$(h_{-1},c_{-1})=(0,0)$ into `sequenceLength` steps of TorchLean operators, each over the whole
batch, which run on both backends.

PyTorch analogy: `torch.nn.LSTM(inputWidth, hiddenWidth, batch_first=True)` for
`batchShape = [batch]`, a single sequence at the default `batchShape = []`.
-/
def Sequential.lstm (sequenceLength inputWidth hiddenWidth : Nat)
    (forgetWeightSeed inputWeightSeed candidateWeightSeed outputWeightSeed : Nat := 0)
    (batchShape : Shape := []) :
    Sequential
      (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  Sequential.fromLayer
    (Layer.lstm
      (sequenceLength := sequenceLength) (inputWidth := inputWidth) (hiddenWidth := hiddenWidth)
      forgetWeightSeed inputWeightSeed candidateWeightSeed outputWeightSeed batchShape)

/-!
## Sum and dropout layers
-/

/-- Reduce-sum the axes `dims`, every axis when `dims` is `none`, to a scalar at the defaults
(`Layer.sum`). PyTorch analogue: `torch.sum`. -/
def Sequential.sum {s : Shape} (dims : Option (List (Fin s.rank)) := none)
    (keepdim : Bool := false) (order : Tensor.ReduceOrder := .leftFold) :
    Sequential s (functional.reductionShape s dims keepdim) :=
  Sequential.fromLayer <| Layer.sum (s := s) dims keepdim order

/--
Dropout layer (active in train mode, identity in eval mode).

PyTorch analogue: `torch.nn.Dropout`.
-/
def Sequential.dropout {s : Shape} (p : Float) (seed : Nat := 0) : Sequential s s :=
  Sequential.fromLayer <| Layer.dropout (s := s) p seed

/-!
## Convolution and pooling
-/

/--
Apply an arbitrary-dimensional convolution to the channel and spatial suffix of a tensor.

The input suffix is `(inChannels, spatial...)`, and the convolution reads the axes of `batchShape`
as its batch (`Layer.conv`).
-/
def Sequential.conv (batchShape : Shape := []) {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : Conv.Config d)
    (kernelSeed : Nat := 0) :
    Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim config.outChannels ((config.convOutputSpatial spatial).to Shape))) :=
  nn.Sequential.fromLayer <|
    Layer.conv batchShape inChannels config.outChannels config.toWindow spatial kernelSeed
      config.weightInit? config.groups config.bias

/--
Apply an arbitrary-dimensional transpose convolution to the channel and spatial suffix, with
`outputPadding` more cells after each spatial axis.

The input suffix is `(inChannels, spatial...)`, behind the axes of `batchShape`
(`Layer.convTranspose`).
-/
def Sequential.convTranspose (batchShape : Shape := []) {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : Conv.Config d)
    (kernelSeed : Nat := 0) (outputPadding : Fin d → Nat := fun _ => 0) :
    Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++ (Shape.dim config.outChannels
        ((config.transposedOutputSpatial spatial outputPadding).to Shape))) :=
  nn.Sequential.fromLayer <|
    Layer.convTranspose batchShape inChannels config.outChannels config.toWindow spatial
      kernelSeed config.weightInit? config.groups outputPadding config.bias

/-- Apply max pooling to the channel and spatial suffix of a tensor, in ceil mode when `ceilMode`
holds (`Layer.maxPool`). -/
def Sequential.maxPool (batchShape : Shape := []) {d channels : Nat} (spatial : Tensor Nat [d])
    (config : Shape.Window d) (ceilMode : Bool := false) :
    Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape))) :=
  nn.Sequential.fromLayer <| Layer.maxPool batchShape channels config spatial ceilMode

/-- Apply average pooling to the channel and spatial suffix of a tensor, in ceil mode when
`ceilMode` holds, counting the padding cells of each window when `countIncludePad` holds
(`Layer.avgPool`). -/
def Sequential.avgPool (batchShape : Shape := []) {d channels : Nat} (spatial : Tensor Nat [d])
    (config : Shape.Window d) (ceilMode : Bool := false) (countIncludePad : Bool := true) :
    Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape))) :=
  nn.Sequential.fromLayer <|
    Layer.avgPool batchShape channels config spatial ceilMode countIncludePad

/-- Global average pooling over every spatial axis, preserving the batch axes and channels, as
one `Op.mean` over the last axis of the matrix with a row per channel of each sample and the
flattened spatial positions as columns: each mean is that of the channel's positions alone. -/
def Sequential.globalAvgPool (batchShape : Shape := []) {d channels : Nat}
    (spatial : Tensor Nat [d]) :
    Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ [channels]) := by
  let spatialShape := spatial.to Shape
  let rows := (batchShape ++ [channels]).size
  let meanRows : Layer (Shape.dim rows spatialShape) (Shape.dim rows .scalar) :=
    { kind := s!"GlobalAvgPool(rank={d})"
      stateShapes := []
      init := .nil
      validateConfig := do
        if channels = 0 then
          throw "GlobalAvgPool: channel count must be positive"
        if spatial.prod = 0 then
          throw "GlobalAvgPool: spatial dimensions must be positive"
      forward := fun _ {α} _ _ =>
        fun {m} _ _ =>
          fun x => show m (Ops.Ref (m := m) (α := α) [rows]) from do
            let matrix ← Ops.apply (m := m) (α := α)
              (.reshape (t := [rows, spatialShape.size]) (by simp)) (x, ())
            Ops.Ref.cast (m := m) (α := α)
                (show Shape.reduce [rows, spatialShape.size] [⟨1, by simp⟩] false = [rows] from
                  Shape.reduce_singleton _ _) <$>
              Ops.apply (m := m) (α := α) (.mean [⟨1, by simp⟩] false) (matrix, ()) }
  let pooled :=
    Sequential.fromLayer (Layer.adaptLeadingShape (batchShape ++ [channels]) meanRows)
  simpa [spatialShape, List.append_assoc] using pooled

/-!
## Normalization
-/

/--
Layer normalization over the trailing axes `normalized` of a tensor.

Every index in `batchShape` selects one block of shape `normalized`. Its entries share a mean and
variance, while scale and bias, of shape `normalized`, are shared across all leading indices.
`batchShape := []` describes a single block. Every extent is allowed, an empty `normalized`
included, and an empty input has an empty output.

`eps` is added to the variance before the square root. Setting `bias := false` keeps only the
learned scale, and `affine := false` removes both learned parameters.
-/
def Sequential.layerNorm (batchShape : Shape := []) {normalized : Shape}
    (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Sequential (batchShape ++ normalized) (batchShape ++ normalized) :=
  Sequential.fromLayer <| Layer.layerNorm batchShape normalized (eps := eps) (affine := affine)
    (bias := bias)

/--
Divide each block over the trailing axes `normalized` by `sqrt(mean(x * x) + eps)`, then apply a
learned scale.

The scale has shape `normalized` and is shared across all leading indices. Setting
`affine := false` removes it from model state. The default `eps` is `1e-5`, independent of the
scalar type. Every extent is allowed, and an empty input has an empty output.
-/
def Sequential.rmsNorm (batchShape : Shape := []) {normalized : Shape}
    (eps : Rat := 1e-5) (affine : Bool := true) :
    Sequential (batchShape ++ normalized) (batchShape ++ normalized) :=
  Sequential.fromLayer <| Layer.rmsNorm batchShape normalized (eps := eps) (affine := affine)

/--
Batch normalization over `(batchShape..., channels, spatial...)` for any spatial rank.

All leading batch axes and spatial axes contribute to each channel's training statistics.
Evaluation uses the running mean and variance. `momentum` controls their moving-average updates,
and `eps` is added to the variance before taking the square root.
-/
def Sequential.batchNorm (batchShape : Shape := []) {d channels : Nat}
    (spatial : Tensor Nat [d]) (momentum : Float := 0.1) (eps : Rat := 1e-5) :
    Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ (Shape.dim channels (spatial.to Shape))) := by
  let shape :=
    batchShape ++ (Shape.dim channels (spatial.to Shape))
  if batchShape.size = 0 then
    exact nn.Sequential.invalid shape shape "BatchNorm"
      "BatchNorm: batch shape must contain at least one element"
  else if channels = 0 then
    exact nn.Sequential.invalid shape shape "BatchNorm"
      "BatchNorm: channel count must be positive"
  else if spatial.prod = 0 then
    exact nn.Sequential.invalid shape shape "BatchNorm"
      "BatchNorm: spatial shape must contain at least one element"
  else
  exact Sequential.fromLayer <| Layer.adaptLeadingShape batchShape <|
    Layer.batchNorm batchShape.size channels (spatial.to Shape)
      (momentum := momentum) (eps := eps)

/--
Group normalization over `(batchShape..., channels, spatial...)` for any spatial rank.

All extents must be positive, and `groups` must be positive and divide `channels`. Within each
sample, each group shares a mean and variance across its channels and spatial positions. Scale and
bias have one entry per channel. Setting `bias := false` keeps only the scale, and
`affine := false` removes both parameters.
-/
def Sequential.groupNorm (batchShape : Shape := []) {d channels : Nat}
    (spatial : Tensor Nat [d]) (groups : Nat)
    (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ (Shape.dim channels (spatial.to Shape))) := by
  let shape :=
    batchShape ++ (Shape.dim channels (spatial.to Shape))
  if batchShape.size = 0 then
    exact nn.Sequential.invalid shape shape "GroupNorm"
      "GroupNorm: batch shape must contain at least one element"
  else if channels = 0 then
    exact nn.Sequential.invalid shape shape "GroupNorm"
      "GroupNorm: channel count must be positive"
  else if spatial.prod = 0 then
    exact nn.Sequential.invalid shape shape "GroupNorm"
      "GroupNorm: spatial shape must contain at least one element"
  else if groups = 0 then
    exact nn.Sequential.invalid shape shape "GroupNorm"
      "GroupNorm: group count must be positive"
  else if groups ≤ channels then
    if hDiv : channels % groups = 0 then
      exact Sequential.fromLayer <| Layer.adaptLeadingShape batchShape <|
        Layer.groupNorm batchShape.size channels groups (spatial.to Shape) hDiv
          (eps := eps) (affine := affine) (bias := bias)
    else
      exact nn.Sequential.invalid shape shape "GroupNorm"
        "GroupNorm: channel count must be divisible by group count"
  else
    exact nn.Sequential.invalid shape shape "GroupNorm"
      "GroupNorm: group count cannot exceed channel count"

/-!
## Attention
-/

/--
Multi-head self-attention over a trailing `(sequenceLength × modelWidth)` shape, with a positive
`sequenceLength`.

An optional boolean `mask` of shape `(sequenceLength × sequenceLength)` lets query `i` attend to key
`j` where entry `[i, j]` is `true`. `Attention.causalMask` is the causal case, `true` for `j ≤ i`.
-/
def Sequential.multiheadAttention (batchShape : Shape := []) {sequenceLength modelWidth : Nat}
    (config : MultiheadAttention.Config)
    (queryWeightSeed keyWeightSeed valueWeightSeed outputWeightSeed : Nat := 0)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (dropoutSeed : Nat := 0) :
    Sequential
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth]) :=
  if sequenceLength = 0 then
    nn.Sequential.invalid
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth])
      "MultiHeadAttention"
      "MultiHeadAttention: sequence length must be positive"
  else
    Sequential.fromLayer <| Layer.adaptLeadingShape batchShape <|
      Layer.multiheadAttention
        batchShape.size sequenceLength modelWidth config.headCount config.headWidth
        (queryWeightSeed := queryWeightSeed)
        (keyWeightSeed := keyWeightSeed)
        (valueWeightSeed := valueWeightSeed)
        (outputWeightSeed := outputWeightSeed)
        (weightInitialization? := config.weightInit?)
        (outputWeightInitialization? := config.outputWeightInit?)
        (mask := mask) (inputBias := config.inputBias) (outputBias := config.outputBias)
        (dropout? := config.dropout?) (dropoutSeed := dropoutSeed)
        (keyValueHeadCount := config.keyValueHeadCount?.getD config.headCount)
        (ropeOffset? := config.rope?.map RoPE.Config.offset)
        (ropeBase := (config.rope?.map RoPE.Config.base).getD 10000)

/-!
## Positional encodings
-/

/--
Add learned positional embeddings to the `(sequenceLength × embeddingWidth)` suffix of a tensor.

PyTorch analogue: `x + position[:sequenceLength]` where `position` is a parameter table.
-/
def Sequential.learnedPositionalEmbedding (batchShape : Shape := [])
    {sequenceLength embeddingWidth : Nat}
    (config : LearnedPositionalEmbedding.Config := {}) (positionSeed : Nat := 0) :
    Sequential
      (batchShape ++ [sequenceLength, embeddingWidth])
      (batchShape ++ [sequenceLength, embeddingWidth]) :=
  let posShape : Shape := [sequenceLength, embeddingWidth]
  let xShape := batchShape ++ posShape
  letI : Shape.CommonBroadcast posShape xShape xShape :=
    Shape.CommonBroadcast.ofCanBroadcastTo (Shape.canBroadcastTo_concat_right batchShape posShape)
  Sequential.fromLayer
    { kind := "LearnedPositionalEmbedding"
      stateShapes := [posShape]
      init := .cons (.scheme config.init positionSeed) .nil
      validateConfig := config.validate sequenceLength embeddingWidth
      forward := fun _ {α} _ _ =>
        fun {m} _ _ =>
          fun pos x =>
            -- Broadcast the positional table across `batchShape`.
            (functional.add (m := m) (α := α) (s₁ := posShape) (s₂ := xShape) pos x)
    }

/--
Add sinusoidal positional encodings to the `(sequenceLength × embeddingWidth)` suffix of a tensor.

The table `PE : (sequenceLength × embeddingWidth)` is `Tensor.sinusoidalPositionalEncoding` with
positions offset by `config.offset`. It is computed at initialization and stored as a non-trainable
buffer, and the forward pass broadcasts it across `batchShape` and adds it to the input.
-/
def Sequential.sinusoidalPositionalEncoding (batchShape : Shape := [])
    {sequenceLength embeddingWidth : Nat}
    (config : SinusoidalPositionalEncoding.Config := {}) :
    Sequential
      (batchShape ++ [sequenceLength, embeddingWidth])
      (batchShape ++ [sequenceLength, embeddingWidth]) :=
  let peShape : Shape := [sequenceLength, embeddingWidth]
  let xShape := batchShape ++ peShape
  let pe0 : Tensor Float peShape :=
    TorchLean.Tensor.sinusoidalPositionalEncoding peShape ⟨0, Nat.zero_lt_two⟩
      ⟨1, Nat.one_lt_two⟩ (Fin.ne_of_val_ne Nat.zero_ne_one) config.offset
  letI : Shape.CommonBroadcast peShape xShape xShape :=
    Shape.CommonBroadcast.ofCanBroadcastTo (Shape.canBroadcastTo_concat_right batchShape peShape)
  Sequential.fromLayer
    { kind := "SinusoidalPositionalEncoding"
      stateShapes := [peShape]
      init := .cons (.tensor pe0) .nil
      roles := .cons .buffer .nil
      validateConfig := config.validate sequenceLength embeddingWidth
      forward := fun _ {α} _ _ =>
        fun {m} _ _ =>
          fun pe x =>
            -- Broadcast `PE : (sequenceLength × embeddingWidth)` across `batchShape`.
            (functional.add (m := m) (α := α) (s₁ := peShape) (s₂ := xShape) pe x)
    }

/--
Apply RoPE to the `(sequenceLength × headWidth)` suffix of a tensor.

The layer computes the standard identity

$$
\operatorname{rope}(x)
  = x \odot \cos + \operatorname{rotatePairs}(x) \odot \sin
$$

where `cos` and `sin` depend on the position, offset by `config.offset`, and on the feature
pair, and broadcast across `batchShape`. Gradients flow through the rotation, but the layer has no
trainable parameters: the precomputed `cos` and `sin` tables are non-trainable buffers. The
rotation is `nn.Layer.RoPE.rotate`, which attention with RoPE applies to its queries and keys. The
pure spec version is `Tensor.rope` in `TorchLean.Tensor.Layers.PositionalEncoding`.

At an odd `headWidth` the rotation pairs the last feature with a zero, which the sign pattern makes
`-0`, so with the factors `1` and `0` the feature comes out as `x * 1 + (-0) * 0 = x`, infinities
and NaN included, as `Tensor.rope` returns it.
-/
def Sequential.rope (batchShape : Shape := []) {sequenceLength headWidth : Nat}
    (config : RoPE.Config := {}) :
    Sequential
      (batchShape ++ [sequenceLength, headWidth])
      (batchShape ++ [sequenceLength, headWidth]) :=
  let angleShape : Shape := [sequenceLength, headWidth]
  -- Precompute cos/sin tables from the sequence length, head width, and starting position.
  let cosineValues := Layer.RoPE.cosines sequenceLength headWidth config.offset config.base
  let sineValues := Layer.RoPE.sines sequenceLength headWidth config.offset config.base
  Sequential.fromLayer
    { kind := "RoPE"
      stateShapes := [angleShape, angleShape]
      init := .cons (.tensor cosineValues) (.cons (.tensor sineValues) .nil)
      roles := .cons .buffer <| .cons .buffer .nil
      validateConfig := config.validate sequenceLength headWidth
      forward := fun _ {α} _ _ => fun {m} _ _ => fun cos sin x =>
        Layer.RoPE.rotate (m := m) (α := α) batchShape cos sin x }

/-!
## Embeddings
-/

/-- Build an embedding table, trainable unless `config.freeze` is set, for bounded token ids
(`Embedding.toIndexedModel`) or dense coefficients (`Embedding.toSequential`). -/
def Embedding.fromSeed (vocabularySize embeddingWidth : Nat) (config : Embedding.Config := {})
    (seed : Nat := 0) :
    Embedding vocabularySize embeddingWidth :=
  Embedding.create (.scheme config.weightInit seed)
    (role := if config.freeze then .frozen else .trainable)
    (validateConfig := config.validate vocabularySize embeddingWidth)

/-!
## Blocks and heads
-/

/-- Convolution, then the activation and optional dropout of `config`, for any spatial rank. -/
def Sequential.convBlock (batchShape : Shape := []) {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : ConvBlock.Config d)
    (kernelSeed dropoutSeed : Nat := 0) :
    Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim config.convolution.outChannels
          ((config.convolution.convOutputSpatial spatial).to Shape))) := by
  let output := batchShape ++
    (Shape.dim config.convolution.outChannels
      ((config.convolution.convOutputSpatial spatial).to Shape))
  let actLayer : Sequential output output :=
    Sequential.fromLayer
      (Layer.activation config.activation)
  let core : Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      output := nn.compose![
    conv batchShape spatial config.convolution kernelSeed,
    actLayer]
  exact match config.dropout? with
  | none => core
  | some p =>
      let dropoutLayer : Sequential output output :=
        dropout (s := output) p (seed := dropoutSeed)
      nn.compose![core, dropoutLayer]

namespace Sequential.transformerEncoderLayer

/-- The state shapes of a normalization of `Sequential.transformerEncoderLayer`: the scale, then
with `bias` the bias. -/
def normShapes (modelWidth : Nat) (bias : Bool) : List Shape :=
  [modelWidth] :: (Layer.optionalShapes bias [modelWidth] ++ [])

/-- The state shapes of the feed-forward network of `Sequential.transformerEncoderLayer`: the weight
and bias of the first map, with `gated` those of the gate, then those of the second map. -/
def feedForwardShapes (modelWidth feedForwardWidth : Nat) (gated : Bool) : List Shape :=
  [feedForwardWidth, modelWidth] :: [feedForwardWidth] ::
    (Layer.optionalShapes gated [feedForwardWidth, modelWidth] ++
    (Layer.optionalShapes gated [feedForwardWidth] ++
    [[modelWidth, feedForwardWidth], [modelWidth]]))

/-- The initialization of a normalization's state (`normShapes`): the scale at ones and, with
`bias`, the bias at zeros. -/
def normInit (modelWidth : Nat) (bias : Bool) : Init.Plan (normShapes modelWidth bias) :=
  .cons (.scheme .ones) ((Layer.optionalInit bias [modelWidth] (.scheme .zeros)).append .nil)

/-- The initialization of the feed-forward network's state (`feedForwardShapes`) under `config`:
the first map and, with `config.gatedFeedForward`, the gate draw their weights from
`config.weightInit?` under `firstWeightSeed` and `gateWeightSeed`, the second map from
`config.residualInit?`, then `config.weightInit?`, under `secondWeightSeed`, each Xavier uniform by
default; every bias starts at zero. -/
def feedForwardInit (config : TransformerEncoderLayer.Config) (modelWidth : Nat)
    (firstWeightSeed secondWeightSeed gateWeightSeed : Nat) :
    Init.Plan (feedForwardShapes modelWidth config.feedForwardWidth config.gatedFeedForward) :=
  let feedForwardWidth := config.feedForwardWidth
  let gated := config.gatedFeedForward
  let firstInitialization :=
    config.weightInit?.getD (.xavierUniform modelWidth feedForwardWidth)
  let secondInitialization :=
    (config.residualInit?.orElse fun _ => config.weightInit?).getD
      (.xavierUniform feedForwardWidth modelWidth)
  .cons (.scheme firstInitialization firstWeightSeed) <| .cons (.scheme .zeros) <|
  (Layer.optionalInit gated [feedForwardWidth, modelWidth]
    (.scheme firstInitialization gateWeightSeed)).append <|
  (Layer.optionalInit gated [feedForwardWidth] (.scheme .zeros)).append <|
  .cons (.scheme secondInitialization secondWeightSeed) <| .cons (.scheme .zeros) .nil

/-- The state shapes of the self-attention of `Sequential.transformerEncoderLayer`, those of its
`Layer.multiheadAttention`. -/
def attentionShapes (sequenceLength modelWidth : Nat) (config : TransformerEncoderLayer.Config) :
    List Shape :=
  Layer.MultiheadAttention.stateShapes sequenceLength modelWidth config.headCount config.headWidth
    (config.keyValueHeadCount?.getD config.headCount) config.attentionInputBias
    config.attentionOutputBias (config.rope?.map RoPE.Config.offset).isSome

/-- The forward pass of `Sequential.transformerEncoderLayer` on the four parts of its state:
`Transformer.EncoderLayer.forward` of the parameters they hold, with the options of `config`, and
zeros when the key and value heads do not divide the heads, which the layer's check rejects. -/
def forward (config : TransformerEncoderLayer.Config) {batch sequenceLength modelWidth : Nat}
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]))
    (attentionDropoutSeed feedForwardDropoutSeed attentionProbabilityDropoutSeed
      feedForwardHiddenDropoutSeed : Nat)
    (mode : Mode) {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (attentionState : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (attentionShapes sequenceLength modelWidth config))
    (norm1 norm2 : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (normShapes modelWidth !config.rmsNorm))
    (feedForward : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (feedForwardShapes modelWidth config.feedForwardWidth config.gatedFeedForward))
    (input : Ops.Ref (m := m) (α := α) [batch, sequenceLength, modelWidth]) :
    m (Ops.Ref (m := m) (α := α) [batch, sequenceLength, modelWidth]) := do
  match ← Layer.MultiheadAttention.parameters (m := m) (α := α) sequenceLength modelWidth
      config.headCount config.headWidth (config.keyValueHeadCount?.getD config.headCount)
      config.attentionInputBias config.attentionOutputBias
      (config.rope?.map RoPE.Config.offset).isSome
      attentionState with
  -- Built only here: a constant bound before the match would be built at every call.
  | none => Ops.const (m := m) (α := α) (Tensor.zeros [batch, sequenceLength, modelWidth])
  | some (selfAttention, rope) =>
      let .cons norm1Scale norm1Rest := norm1
      let (norm1Bias, _) :=
        Layer.takeOptional (!config.rmsNorm) [modelWidth] norm1Rest
      let .cons norm2Scale norm2Rest := norm2
      let (norm2Bias, _) :=
        Layer.takeOptional (!config.rmsNorm) [modelWidth] norm2Rest
      let .cons linear1Weight (.cons linear1Bias rest) := feedForward
      let (gateWeight, rest) := Layer.takeOptional config.gatedFeedForward
        [config.feedForwardWidth, modelWidth] rest
      let (gateBias, rest) := Layer.takeOptional config.gatedFeedForward
        [config.feedForwardWidth] rest
      let .cons linear2Weight (.cons linear2Bias .nil) := rest
      let layer : Transformer.EncoderLayer (Ops.Ref (m := m) (α := α)) config.headCount
          modelWidth config.headWidth config.feedForwardWidth
          (config.keyValueHeadCount?.getD config.headCount) :=
        { selfAttention, norm1Scale, norm1Bias, norm2Scale, norm2Bias
          feedForward :=
            { linear1Weight, linear1Bias := some linear1Bias, gateWeight, gateBias,
              linear2Weight, linear2Bias := some linear2Bias } }
      layer.forward input mask config.normalizeFirst config.rmsNorm
        (fun x => config.activation.forward (m := m) (α := α) x) (mode == .train)
        (dropout? := config.dropout?) (attentionDropout? := config.attentionDropout?)
        (feedForwardDropout? := config.feedForwardDropout?)
        (attentionDropoutSeed := attentionDropoutSeed)
        (feedForwardDropoutSeed := feedForwardDropoutSeed)
        (attentionProbabilityDropoutSeed := attentionProbabilityDropoutSeed)
        (feedForwardHiddenDropoutSeed := feedForwardHiddenDropoutSeed) (rope := rope)
        (eps := Rat.cast config.normEpsilon)

end Sequential.transformerEncoderLayer

/--
Transformer encoder layer: one layer whose forward pass is `Transformer.EncoderLayer.forward` of
the parameters in its state, with the options of `config`.

Post-norm, the default, the state is the self-attention's (`Layer.multiheadAttention`), the first
normalization, the feed-forward network and the second normalization; pre-norm
(`config.normalizeFirst`) it is the first normalization, the self-attention, the second
normalization and the feed-forward network. A LayerNorm holds its scale and bias, starting at one
and zero, and an RMSNorm (`config.rmsNorm`) its scale. The feed-forward network holds the weight
`(feedForwardWidth × modelWidth)` and bias of its first affine map, with `config.gatedFeedForward`
the weight and bias of the gate, then the weight and bias of its second map. The first map and
the gate draw their weights from `config.weightInit?` under `firstWeightSeed` and
`gateWeightSeed`, the second from `config.residualInit?`, then `config.weightInit?`, under
`secondWeightSeed`, each Xavier uniform by default, and the biases start at zero.

In training the layer drops out the attention probabilities with `config.attentionDropout?`, the
attention output with `config.dropout?`, the hidden feed-forward units with
`config.feedForwardDropout?` and the feed-forward output with `config.dropout?`, under
`attentionProbabilityDropoutSeed`, `attentionDropoutSeed`, `feedForwardHiddenDropoutSeed` and
`feedForwardDropoutSeed`. Its check is `config.validateFor sequenceLength modelWidth`, then the
attention's checks and the activation's.

PyTorch analogue: `torch.nn.TransformerEncoderLayer` with `batch_first=True`.
-/
def Sequential.transformerEncoderLayer (batchShape : Shape := []) {sequenceLength modelWidth : Nat}
    (config : TransformerEncoderLayer.Config)
    (queryWeightSeed keyWeightSeed valueWeightSeed outputWeightSeed : Nat := 0)
    (firstWeightSeed secondWeightSeed gateWeightSeed : Nat := 0)
    (attentionDropoutSeed feedForwardDropoutSeed : Nat := 0)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (attentionProbabilityDropoutSeed feedForwardHiddenDropoutSeed : Nat := 0) :
    Sequential
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth]) :=
  let batch := batchShape.size
  let feedForwardWidth := config.feedForwardWidth
  let attention := Layer.multiheadAttention batch sequenceLength modelWidth config.headCount
    config.headWidth queryWeightSeed keyWeightSeed valueWeightSeed outputWeightSeed
    config.weightInit? config.residualInit? mask config.attentionInputBias
    config.attentionOutputBias config.attentionDropout? attentionProbabilityDropoutSeed
    (config.keyValueHeadCount?.getD config.headCount) (config.rope?.map RoPE.Config.offset)
    ((config.rope?.map RoPE.Config.base).getD 10000)
  let attentionShapes := transformerEncoderLayer.attentionShapes sequenceLength modelWidth config
  let attentionInit : Init.Plan attentionShapes := attention.init
  let attentionRoles : StateRoles attentionShapes := attention.roles
  let normBias := !config.rmsNorm
  let normShapes := transformerEncoderLayer.normShapes modelWidth normBias
  let normInit : Init.Plan normShapes := transformerEncoderLayer.normInit modelWidth normBias
  let gated := config.gatedFeedForward
  let feedForwardShapes :=
    transformerEncoderLayer.feedForwardShapes modelWidth feedForwardWidth gated
  let feedForwardInit : Init.Plan feedForwardShapes :=
    transformerEncoderLayer.feedForwardInit config modelWidth firstWeightSeed secondWeightSeed
      gateWeightSeed
  let validateConfig : Except String Unit := do
    config.validateFor sequenceLength modelWidth
    attention.validateConfig
    config.activation.validate
  let kind := s!"TransformerEncoderLayer(heads={config.headCount}, " ++
    s!"headWidth={config.headWidth}, feedForwardWidth={feedForwardWidth}, " ++
    s!"activation={config.activation.name}, normalizeFirst={config.normalizeFirst}, " ++
    s!"rmsNorm={config.rmsNorm}, gated={gated})"
  let layer : Layer [batch, sequenceLength, modelWidth] [batch, sequenceLength, modelWidth] :=
    if config.normalizeFirst then
      { kind, validateConfig
        stateShapes := normShapes ++ (attentionShapes ++ (normShapes ++ feedForwardShapes))
        init := normInit.append (attentionInit.append (normInit.append feedForwardInit))
        roles := (StateRoles.all .trainable (ss := normShapes)).append
          (attentionRoles.append (StateRoles.all .trainable))
        forward := fun mode {α} _ _ => fun {m} _ _ =>
          CurriedRef.curry
            (Ref := fun shape => Ops.Ref (m := m) (α := α) shape)
            (ss := (normShapes ++ (attentionShapes ++ (normShapes ++ feedForwardShapes))) ++
              [[batch, sequenceLength, modelWidth]])
            (β := m (Ops.Ref (m := m) (α := α) [batch, sequenceLength, modelWidth]))
            fun arguments => do
              let (state, input) := Pack.unsnoc arguments
              let (norm1, state) := Pack.split (ss₁ := normShapes) state
              let (attentionState, state) := Pack.split (ss₁ := attentionShapes) state
              let (norm2, feedForward) := Pack.split (ss₁ := normShapes) state
              transformerEncoderLayer.forward config mask attentionDropoutSeed
                feedForwardDropoutSeed attentionProbabilityDropoutSeed
                feedForwardHiddenDropoutSeed mode attentionState norm1 norm2 feedForward input }
    else
      { kind, validateConfig
        stateShapes := attentionShapes ++ (normShapes ++ (feedForwardShapes ++ normShapes))
        init := attentionInit.append (normInit.append (feedForwardInit.append normInit))
        roles := attentionRoles.append (StateRoles.all .trainable)
        forward := fun mode {α} _ _ => fun {m} _ _ =>
          CurriedRef.curry
            (Ref := fun shape => Ops.Ref (m := m) (α := α) shape)
            (ss := (attentionShapes ++ (normShapes ++ (feedForwardShapes ++ normShapes))) ++
              [[batch, sequenceLength, modelWidth]])
            (β := m (Ops.Ref (m := m) (α := α) [batch, sequenceLength, modelWidth]))
            fun arguments => do
              let (state, input) := Pack.unsnoc arguments
              let (attentionState, state) := Pack.split (ss₁ := attentionShapes) state
              let (norm1, state) := Pack.split (ss₁ := normShapes) state
              let (feedForward, norm2) := Pack.split (ss₁ := feedForwardShapes) state
              transformerEncoderLayer.forward config mask attentionDropoutSeed
                feedForwardDropoutSeed attentionProbabilityDropoutSeed
                feedForwardHiddenDropoutSeed mode attentionState norm1 norm2 feedForward input }
  Sequential.fromLayer (Layer.adaptLeadingShape batchShape layer)

end nn
end TorchLean

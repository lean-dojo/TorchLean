/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream modules reach the marked imports through this module. Import shaking cannot see
-- those downstream uses, so keep the marked imports.
module -- shake: keep-downstream

public import TorchLean.NN.Random -- shake: keep
public import TorchLean.NN.Builder.Sequential -- shake: keep
public import TorchLean.NN.Functional.Spectral
public import TorchLean.NN.Functional.Fourier.Transform
public import TorchLean.NN.Models.Classifier

@[expose] public section

namespace TorchLean

/-!
# Seeded model builders

The standard layer constructors live here. Each returns an `nn.Builder`, which draws deterministic
initialization seeds from a seed stream. Most correspond to `torch.nn` modules: `nn.linear` to
`torch.nn.Linear`, `nn.conv` to `torch.nn.Conv1d`, `Conv2d` or `Conv3d` by spatial rank,
`nn.lstm` to `torch.nn.LSTM`, and so on. Their implementations, which take seeds as arguments,
mostly live in `nn.Sequential` (`TorchLean.NN.Builder.Sequential`). `nn.linear` and `nn.op` build
their runtime layers here, and `nn.classifierHead` and `nn.mlp` compose other builders.
`nn.withSeed`, `nn.withInitializationSeed` and `nn.withDropoutSeed` draw seeds inside a builder.

`nn.build seed` turns a builder into a model with fixed seeds. `nn.Sequential` lives in `Type 1`
because every layer stores an execution-polymorphic forward program, so it cannot be returned
directly from `IO`. A program draws a base seed in `IO` and then calls `nn.build` to construct the
model purely. `nn.buildIO` returns the drawn seed in a `Built` value that `IO` can carry, and
`(← nn.buildIO builder).model` is the model.
-/

namespace nn

universe u v


-- Recurrent builders and runtime layer constructors use the same dimension checks. Calling the
-- runtime helper here keeps validation consistent before either path allocates model state.
open Layer (validateRecurrent)

/--
Build a value from a deterministic initialization seed.

Example:
```lean
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 8, nn.op .relu, nn.linear 8 1]

-- A fixed seed gives the same weights on every run. The default Xavier-uniform initialization uses
-- only correctly rounded binary64 operations, so they also agree across machines.
def built : nn.Sequential [2] [1] := nn.build 7 model
```
-/
def build {α : Type u} (seed : Nat) (builder : Builder α) : α :=
  let (value, _) := builder { seed := seed }
  value

/-- Consume one initialization seed and continue building in the same result universe. -/
def withSeed {α : Type u} (continuation : Nat → Builder α) : Builder α :=
  fun state =>
    let (seed, nextState) := Random.SeedStream.next state
    continuation seed nextState

/--
The builder that runs `builder` and applies `f` to the value it builds, drawing the same seeds.
Unlike `Functor.map`, `f` may change universe: a builder of `nn.Sequential` models (`Type 1`)
applies `Embedding.toSequential` to the table that `nn.embedding` builds (`Type`), which a `do`
block, whose binds stay in one universe, cannot bind.
-/
def Builder.map {α : Type u} {β : Type v} (f : α → β) (builder : Builder α) : Builder β :=
  fun stream =>
    let built := builder stream
    (f built.1, built.2)

/--
Draw a seed for `continuation` unless `initialization` is `.zeros` or `.ones`, which need none.
In those two cases `continuation` receives 0 and the stream does not advance.
-/
def withInitializationSeed {α : Type u}
    (initialization : Init.Scheme) (continuation : Nat → Builder α) : Builder α :=
  match initialization with
  | .zeros | .ones => continuation 0
  | _ => withSeed continuation

/--
Draw a seed for `continuation` if the dropout site needs one. An absent site (`none`) and the
probabilities 0 and 1, whose training masks are not random, draw none: `continuation` receives 0 and
the stream does not advance.
-/
def withDropoutSeed {α : Type u}
    (probability : Option Float) (continuation : Nat → Builder α) : Builder α :=
  match probability with
  | some probability =>
      if probability == 0.0 || probability == 1.0 then continuation 0 else withSeed continuation
  | none => continuation 0

/-!
## Layer constructors

Each builder validates its configuration and draws only the seeds that its random initializers and
dropout masks need. Most delegate to an implementation in `nn.Sequential`. `nn.linear` and `nn.op`
build their runtime layers here, and `nn.classifierHead` and blocks such as `nn.mlp` compose other
builders. A configuration that fails validation yields a placeholder model, which model validation
rejects before any state is allocated.
-/

/--
Build global average pooling, which averages each channel over all spatial positions and draws no
seed. PyTorch analogue, for two spatial axes: `torch.nn.AdaptiveAvgPool2d(1)` followed by
`torch.nn.Flatten()`.

Example:
```lean
-- Averages each `8 x 8` map to one value per channel, as is common before a classifier head.
def model : nn.Builder (nn.Sequential [3, 8, 8] [3]) :=
  nn.globalAvgPool [8, 8] (channels := 3)
```
-/
def globalAvgPool {d channels : Nat}
    (spatial : Tensor Nat [d]) (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ [channels])) :=
  pure <| nn.Sequential.globalAvgPool batchShape (channels := channels) spatial

/--
Build the parameter-free layer `Layer.op o` of one registered operator without consuming a seed.

Example:
```lean
def model : nn.Builder (nn.Sequential [2] [3]) :=
  nn.Sequential![nn.linear 2 8, nn.op .relu, nn.linear 8 3, nn.op (.softmax ⟨0, by decide⟩)]
```
-/
def op {σ τ : Shape} {rest : List Port} (o : Op [.value σ] (.value τ :: rest))
    (h : o.need = .none := by rfl) : Builder (Sequential σ τ) :=
  pure (Sequential.fromLayer (Layer.op o h))

/-- Build the parameter-free layer of the activation `k` (`Layer.activation`) without consuming a
seed. PyTorch analogues: `torch.nn.ReLU()`, `nn.ReLU6()`, `nn.Hardtanh(-1, 1)`, `nn.LeakyReLU(0.2)`
and `nn.ELU()`, written `activation .relu`, `activation (.hardtanh 0 6)`,
`activation (.hardtanh (-1) 1)`, `activation (.leakyReLU (1 / 5))` and `activation (.elu 1)`. -/
def activation {s : Shape} (k : Activation.Kind) : Builder (Sequential s s) :=
  pure (Sequential.fromLayer (Layer.activation k))

/-- Build a reduction that sums the axes `dims`, every axis when `dims` is `none`, to a scalar at
the defaults (`Sequential.sum`; PyTorch: `torch.sum`). -/
def sum {shape : Shape} (dims : Option (List (Fin shape.rank)) := none) (keepdim : Bool := false)
    (order : Tensor.ReduceOrder := .leftFold) :
    Builder (Sequential shape (functional.reductionShape shape dims keepdim)) :=
  pure (nn.Sequential.sum (s := shape) dims keepdim order)

/--
Build max pooling over arbitrary spatial rank with the pooling window `config`, in ceil mode when
`ceilMode` holds. PyTorch analogue: `torch.nn.MaxPool2d` for two spatial axes, and `MaxPool1d` or
`MaxPool3d` for one or three.

Example:
```lean
def spatial : Tensor Nat [2] := [8, 8]

def pooling : Shape.Window 2 :=
  { kernel := ![2, 2], stride := ![2, 2] }

-- Non-overlapping `2 x 2` windows halve both spatial axes and leave the channel count alone.
def model : nn.Builder (nn.Sequential [3, 8, 8] [3, 4, 4]) :=
  nn.maxPool spatial pooling (channels := 3)
```
-/
def maxPool {d channels : Nat} (spatial : Tensor Nat [d])
    (config : Shape.Window d) (batchShape : Shape := []) (ceilMode : Bool := false) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape)))) :=
  match config.validatePool channels spatial ceilMode (kind := "MaxPool") with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim channels (spatial.to Shape)))
        (batchShape ++
          (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape)))
        "MaxPool" message
  | .ok () =>
      pure (nn.Sequential.maxPool batchShape (channels := channels) spatial config ceilMode)

/--
Build average pooling over arbitrary spatial rank with the pooling window `config`, in ceil mode
when `ceilMode` holds, each average counting the padding cells of its window when
`countIncludePad` holds. PyTorch analogue: `torch.nn.AvgPool2d` for two spatial axes, and
`AvgPool1d` or `AvgPool3d` for one or three.
-/
def avgPool {d channels : Nat} (spatial : Tensor Nat [d])
    (config : Shape.Window d) (batchShape : Shape := []) (ceilMode : Bool := false)
    (countIncludePad : Bool := true) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape)))) :=
  match config.validatePool channels spatial ceilMode (kind := "AvgPool") with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim channels (spatial.to Shape)))
        (batchShape ++
          (Shape.dim channels ((config.poolOutputSpatial spatial ceilMode).to Shape)))
        "AvgPool" message
  | .ok () =>
      pure (nn.Sequential.avgPool batchShape (channels := channels) spatial config ceilMode
        countIncludePad)

/--
Build nearest-neighbour upsampling of the spatial axes, `axes` holding each extent with its integer
factor (`Layer.upsampleNearest`). PyTorch analogue: `torch.nn.Upsample(scale_factor=factors,
mode="nearest")`.
-/
def upsampleNearest {channels : Nat} (axes : List (Nat × Nat)) (batchShape : Shape := []) :
    Builder (Sequential (batchShape ++ channels :: functional.Upsample.input axes)
      (batchShape ++ channels :: functional.Upsample.output axes)) :=
  pure (Sequential.fromLayer (Layer.upsampleNearest batchShape channels axes))

/--
Build a pixel shuffle with factor `r` (`Layer.pixelShuffle`). PyTorch analogue:
`torch.nn.PixelShuffle(r)`.
-/
def pixelShuffle {channels height width : Nat} (r : Nat) (batchShape : Shape := []) :
    Builder (Sequential (batchShape ++ [channels * (r * r), height, width])
      (batchShape ++ [channels, height * r, width * r])) :=
  pure (Sequential.fromLayer (Layer.pixelShuffle batchShape channels height width r))

/--
Build a transpose convolution over arbitrary spatial rank with `outputPadding` more cells after
each spatial axis, seeding its kernel when initialization is stochastic, with a bias when
`config.bias` holds. `validateConvTranspose` checks the configuration on the transposed output
grid `config.transposedOutputSpatial spatial outputPadding`, as the layer's check does. PyTorch
analogue: `torch.nn.ConvTranspose2d` for two spatial axes, and `ConvTranspose1d` or
`ConvTranspose3d` for one or three.
-/
def convTranspose {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : Conv.Config d)
    (batchShape : Shape := []) (outputPadding : Fin d → Nat := fun _ => 0) :
    Builder (Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++ (Shape.dim config.outChannels
        ((config.transposedOutputSpatial spatial outputPadding).to Shape)))) :=
  match nn.validateConvTranspose inChannels config.outChannels config.groups spatial
      config.toWindow outputPadding (config.kernelInit inChannels (transposed := true)) with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
        (batchShape ++ (Shape.dim config.outChannels
          ((config.transposedOutputSpatial spatial outputPadding).to Shape)))
        "ConvTranspose" message
  | .ok () =>
      withInitializationSeed (config.kernelInit inChannels (transposed := true)) fun kernelSeed =>
        pure <| nn.Sequential.convTranspose batchShape spatial config kernelSeed outputPadding

/--
Build an affine layer, consuming seeds only for stochastic initializers.

The layer is `nn.Layer.linear`, one `Op.linear` at the leading shape `batchShape`, and the
weight's seed is drawn before the bias's. PyTorch analogue: `torch.nn.Linear` on an input of shape
`[..., inFeatures]`.

Example:
```lean
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]

-- With a leading batch axis, the same layer maps `[16, 2]` to `[16, 8]`.
def batched : nn.Builder (nn.Sequential [16, 2] [16, 8]) :=
  nn.linear 2 8 (batchShape := [16])
```
-/
def linear (inFeatures outFeatures : Nat) (batchShape : Shape := [])
    (config : Linear.Config := {}) :
    Builder (Sequential
      (batchShape ++ [inFeatures])
      (batchShape ++ [outFeatures])) :=
  match config.validate inFeatures outFeatures with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ [inFeatures])
        (batchShape ++ [outFeatures])
        "Linear" message
  | .ok () =>
      let weightInitialization :=
        config.weightInit?.getD (.xavierUniform inFeatures outFeatures)
      withInitializationSeed weightInitialization fun weightSeed =>
        withInitializationSeed config.biasInit fun biasSeed =>
          pure <| Sequential.fromLayer
            (Layer.linear inFeatures outFeatures batchShape config weightSeed biasSeed)

/--
Build the classification head `nn.Sequential.classifierHead`: flatten the feature suffix and apply
an affine layer with `classCount` outputs, whose seeds are drawn as `nn.linear` draws them. The
feature size and `classCount` must be positive. PyTorch analogue: `torch.nn.Flatten()` followed by
`torch.nn.Linear(featureShape.size, classCount)`.
-/
def classifierHead {featureShape : Shape} (classCount : Nat)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ featureShape)
      (batchShape ++ [classCount])) :=
  let input := batchShape ++ featureShape
  let output := batchShape ++ [classCount]
  if featureShape.size = 0 then
    pure <| nn.Sequential.invalid input output "Classifier"
      "Classifier: feature size must be positive"
  else if classCount = 0 then
    pure <| nn.Sequential.invalid input output "Classifier"
      "Classifier: class count must be positive"
  else
    withInitializationSeed (.xavierUniform featureShape.size classCount) fun weightSeed =>
      withInitializationSeed ({} : Linear.Config).biasInit fun biasSeed =>
        pure <| Sequential.classifierHead batchShape featureShape classCount
          (weightSeed := weightSeed) (biasSeed := biasSeed)


/--
Build a seeded recurrent neural network over a fixed sequence length.

The recurrent computation acts independently over every index in `batchShape`, and its parameters
are shared across those indices; each time step is one operator per cell operation over the whole
batch (`nn.Layer.rnn`). The default `batchShape := []` is a single sequence, and `[batch]` gives
the usual batched model. PyTorch analogue: `torch.nn.RNN(inputSize, hiddenSize)` with its
default tanh, and with `batch_first=True` when `batchShape` is `[batch]`.
-/
def rnn (sequenceLength inputSize hiddenSize : Nat) (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sequenceLength] ++ [inputSize])
      (batchShape ++ [sequenceLength] ++ [hiddenSize])) :=
  let input := batchShape ++ [sequenceLength] ++ [inputSize]
  let output := batchShape ++ [sequenceLength] ++ [hiddenSize]
  match validateRecurrent
      "RNN" sequenceLength inputSize hiddenSize with
  | .error message =>
      pure <| nn.Sequential.invalid input output "RNN" message
  | .ok () =>
      withSeed fun weightSeed =>
        pure <| by
          simpa only [← List.append_cons] using
            nn.Sequential.rnn sequenceLength inputSize hiddenSize weightSeed batchShape

/--
Build a seeded GRU, shared over every index in `batchShape`, each time step one operator per cell
operation over the whole batch (`nn.Layer.gru`).

The default convention `resetAfter` is the recurrence of `torch.nn.GRU` with its four packed
parameter tensors; it draws one seed for each of its input and recurrent weight matrices and keeps
both biases independent. Choose `resetBefore` for Cho et al.'s cell, which resets the previous
hidden state before the recurrent matrix and draws one seed for each of its reset, update and
candidate matrices.
-/
def gru (sequenceLength inputSize hiddenSize : Nat) (batchShape : Shape := [])
    (convention : GRU.Convention := .resetAfter) :
    Builder (Sequential
      (batchShape ++ [sequenceLength] ++ [inputSize])
      (batchShape ++ [sequenceLength] ++ [hiddenSize])) :=
  let input := batchShape ++ [sequenceLength] ++ [inputSize]
  let output := batchShape ++ [sequenceLength] ++ [hiddenSize]
  match validateRecurrent
      "GRU" sequenceLength inputSize hiddenSize with
  | .error message =>
      pure <| nn.Sequential.invalid input output "GRU" message
  | .ok () =>
      let layer (weightSeeds : Array Nat) : Builder (Sequential input output) :=
        pure <| by
          simpa only [input, output, ← List.append_cons] using
            nn.Sequential.gru sequenceLength inputSize hiddenSize convention weightSeeds batchShape
      withSeed fun first =>
        withSeed fun second =>
          match convention with
          | .resetAfter => layer #[first, second]
          | .resetBefore => withSeed fun third => layer #[first, second, third]

/-- Build a seeded selective Mamba layer, shared over every index in `batchShape`. The step of
`nn.Layer.mamba` has no leading shape, so the batch runs one sequence at a time
(`Sequential.batchRecurrent`). -/
def mamba (sequenceLength inputWidth hiddenWidth : Nat) (batchShape : Shape := [])
    (options : Mamba.Options := {}) :
    Builder (Sequential
      (batchShape ++ [sequenceLength] ++ [inputWidth])
      (batchShape ++ [sequenceLength] ++ [hiddenWidth])) :=
  let input := batchShape ++ [sequenceLength] ++ [inputWidth]
  let output := batchShape ++ [sequenceLength] ++ [hiddenWidth]
  match (do
      validateRecurrent "Mamba" sequenceLength inputWidth hiddenWidth
      options.validate) with
  | .error message =>
      pure <| nn.Sequential.invalid input output "Mamba" message
  | .ok () =>
      withSeed fun inputWeightSeed =>
        withSeed fun stateWeightSeed =>
          withSeed fun gateWeightSeed =>
            pure <| nn.Sequential.batchRecurrent batchShape
              (nn.Sequential.mamba sequenceLength inputWidth hiddenWidth
                 inputWeightSeed stateWeightSeed gateWeightSeed (options := options))

/--
Build a seeded long short-term memory layer, shared over every index in `batchShape`, each time
step one operator per cell operation over the whole batch (`nn.Layer.lstm`). PyTorch
analogue: `torch.nn.LSTM(inputSize, hiddenSize)`, with `batch_first=True` when `batchShape` is
`[batch]`.

Example:
```lean
-- Sixteen timesteps of width 8 in, sixteen hidden states of width 32 out.
def model : nn.Builder (nn.Sequential [16, 8] [16, 32]) :=
  nn.lstm 16 8 32
```
-/
def lstm (sequenceLength inputSize hiddenSize : Nat) (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sequenceLength] ++ [inputSize])
      (batchShape ++ [sequenceLength] ++ [hiddenSize])) :=
  let input := batchShape ++ [sequenceLength] ++ [inputSize]
  let output := batchShape ++ [sequenceLength] ++ [hiddenSize]
  match validateRecurrent
      "LSTM" sequenceLength inputSize hiddenSize with
  | .error message =>
      pure <| nn.Sequential.invalid input output "LSTM" message
  | .ok () =>
      withSeed fun forgetWeightSeed =>
        withSeed fun inputWeightSeed =>
          withSeed fun candidateWeightSeed =>
            withSeed fun outputWeightSeed =>
              pure <| by
                simpa only [← List.append_cons] using
                  nn.Sequential.lstm sequenceLength inputSize hiddenSize
                    forgetWeightSeed inputWeightSeed candidateWeightSeed outputWeightSeed batchShape

/--
Build an arbitrary-rank convolution, seeding its kernel when initialization is stochastic, with a
bias when `config.bias` holds. PyTorch analogue: `torch.nn.Conv2d` for two spatial axes, and
`Conv1d` or `Conv3d` for one or three.

The output grid is `config.convOutputSpatial spatial`, or `outSpatial` with the proof `hOut` that it
is that grid. `hOut` is found by `rfl` for the default and by `Shape.Window.convOutputSpatial_unit`
for a pointwise convolution, whose window is `Shape.Window.unit`.

Example:
```lean
def spatial : Tensor Nat [2] := [8, 8]

def convolution : nn.Conv.Config 2 :=
  { outChannels := 4, kernel := ![3, 3] }

-- One `8 x 8` channel in, four `6 x 6` feature maps out: without padding, the `3 x 3` kernel
-- removes a one-pixel border on each side.
def model : nn.Builder (nn.Sequential [1, 8, 8] [4, 6, 6]) :=
  nn.conv spatial convolution (inChannels := 1)

-- A pointwise convolution from four channels to two keeps the `8 x 8` grid of any input.
def projection : nn.Builder (nn.Sequential [4, 8, 8] [2, 8, 8]) :=
  nn.conv spatial ((Shape.Window.unit _).convolution 2) (inChannels := 4) (outSpatial := spatial)
```
-/
def conv {d : Nat} {inChannels : Nat} (spatial : Tensor Nat [d])
    (config : Conv.Config d) (batchShape : Shape := [])
    (outSpatial : Tensor Nat [d] := config.convOutputSpatial spatial)
    (hOut : config.convOutputSpatial spatial = outSpatial := by
      first
        | with_reducible rfl
        | exact Shape.Window.convOutputSpatial_unit _) :
    Builder (Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++ (Shape.dim config.outChannels (outSpatial.to Shape)))) :=
  hOut ▸ match config.validate inChannels spatial (kind := "Conv") with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
        (batchShape ++
          (Shape.dim config.outChannels ((config.convOutputSpatial spatial).to Shape)))
        "Conv" message
  | .ok () =>
      withInitializationSeed (config.kernelInit inChannels) fun kernelSeed =>
        pure <| nn.Sequential.conv batchShape (inChannels := inChannels) spatial config
          kernelSeed

/--
Build batch normalization with learned scale and bias and stored running statistics.

Training computes one mean and variance per channel across the batch and spatial axes, and updates
each stored statistic to `(1 - momentum) * running + momentum * batch`. Evaluation uses the stored
statistics. `eps` is added to the variance before taking its square root. Scale and running
variance start at one, while bias and running mean start at zero. PyTorch analogue:
`torch.nn.BatchNorm2d(channels, momentum=0.1)` for two spatial axes, and `BatchNorm1d` or
`BatchNorm3d` for one or three.

Example:
```lean
-- The output shape equals the input shape. The running mean and variance are persistent
-- buffers, updated in training mode and only read in eval mode.
def model : nn.Builder (nn.Sequential [3, 8, 8] [3, 8, 8]) :=
  nn.batchNorm [8, 8] (momentum := 0.1) (channels := 3)
```
-/
def batchNorm {d channels : Nat}
    (spatial : Tensor Nat [d]) (momentum : Float := 0.1)
    (batchShape : Shape := []) (eps : Rat := 1e-5) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))) :=
  pure <| nn.Sequential.batchNorm batchShape spatial (momentum := momentum) (eps := eps)

/--
Build group normalization with equal, contiguous groups of channels.

Each sample's groups have separate means and variances, computed over their channels and spatial
positions. The channel count must be divisible by the positive group count. Scale and bias have
one entry per channel. `bias := false` keeps only the scale, and `affine := false` removes both.
`eps` is added to each group's variance before taking its square root. PyTorch analogue:
`torch.nn.GroupNorm(groups, channels)`.
-/
def groupNorm {d channels : Nat}
    (spatial : Tensor Nat [d]) (groups : Nat) (batchShape : Shape := [])
    (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))) :=
  pure <| nn.Sequential.groupNorm batchShape spatial groups (eps := eps) (affine := affine)
    (bias := bias)

/--
Build instance normalization using each sample and channel's spatial mean and variance: the group
normalization of `groupNorm` with one group per channel, so the layer and its configuration errors
are GroupNorm's.

The layer uses current input statistics in both training and evaluation. Scale and bias each
have one entry per channel and start at one and zero. Both are enabled by default. `bias := false`
keeps only the scale, and `affine := false` removes both. `eps` is added to the variance before
taking its square root. PyTorch analogue: `torch.nn.InstanceNorm2d(channels, affine=True)` for
two spatial axes.
-/
def instanceNorm {d channels : Nat}
    (spatial : Tensor Nat [d]) (batchShape : Shape := [])
    (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Builder (Sequential
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))
      (batchShape ++ (Shape.dim channels (spatial.to Shape)))) :=
  groupNorm spatial channels batchShape (eps := eps) (affine := affine) (bias := bias)

/--
Build an embedding table of `numEmbeddings` rows of width `embeddingDim`. PyTorch analogue:
`torch.nn.Embedding(numEmbeddings, embeddingDim)`. `Embedding.toIndexedModel` looks rows up at
bounded token indices of type `Fin numEmbeddings`, and `Embedding.toSequential` multiplies dense
coefficients over the vocabulary, such as one-hot or soft token distributions, by the table.

Example:
```lean
-- A vocabulary of 256 byte tokens, each mapped to a 32-dimensional row.
def table : nn.Embedding 256 32 :=
  nn.build 0 (nn.embedding 256 32)

-- `table.toIndexedModel` fixes the index shape: a length-16 token window becomes `[16, 32]`.
def model : nn.IndexedModel [16] [16, 32] (Fin 256) :=
  table.toIndexedModel [16]

-- The same table on 16 rows of dense coefficients over the 256 tokens.
def dense : nn.Sequential [16, 256] [16, 32] :=
  table.toSequential [16]

-- Inside a builder, `nn.Builder.map` applies `toSequential` to the table it builds.
def denseLayer : nn.Builder (nn.Sequential [16, 256] [16, 32]) :=
  (nn.embedding 256 32).map (·.toSequential [16])
```
-/
def embedding (numEmbeddings embeddingDim : Nat) (config : Embedding.Config := {}) :
    Builder (Embedding numEmbeddings embeddingDim) :=
  match config.validate numEmbeddings embeddingDim with
  | .error message =>
      pure <| Embedding.invalid numEmbeddings embeddingDim message
  | .ok () =>
      withInitializationSeed config.weightInit fun seed =>
        pure <| nn.Embedding.fromSeed numEmbeddings embeddingDim config seed

/--
A model of index tensors of shape `input` with entries in `Fin numEmbeddings`, such as token ids:
the rows of a fresh `numEmbeddings × embeddingDim` table at the indices
(`Embedding.toIndexedModel`), then `body` on them. The table draws its seed first, then `body`.
PyTorch analogue: `nn.Sequential(nn.Embedding(numEmbeddings, embeddingDim), body)` on integer ids.
On CUDA the lookup reads the indices on the device, so no one-hot rows are built or multiplied.

Example:
```lean
-- Windows of eight tokens over 16 tokens, each looked up as a row of width 4, then projected to
-- the 16 next-token logits.
def languageModel : nn.Builder (nn.IndexedModel [2, 8] [2, 8, 16] (Fin 16)) :=
  nn.embedded 16 4 [2, 8] (nn.linear 4 16 (batchShape := [2, 8]))
```
-/
def embedded (numEmbeddings embeddingDim : Nat) (input : Shape) {τ : Shape}
    (body : Builder (Sequential (input ++ [embeddingDim]) τ)) (config : Embedding.Config := {}) :
    Builder (IndexedModel input τ (Fin numEmbeddings)) :=
  fun stream =>
    let (table, afterTable) := embedding numEmbeddings embeddingDim config stream
    let (rest, afterRest) := body afterTable
    ((table.toIndexedModel input).andThen rest, afterRest)

/-- Build deterministic sinusoidal positional encoding over a sequence suffix. -/
def sinusoidalPositionalEncoding (batchShape : Shape := [])
    {sequenceLength embeddingWidth : Nat}
    (config : SinusoidalPositionalEncoding.Config := {}) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, embeddingWidth])
      (batchShape ++ [sequenceLength, embeddingWidth])) :=
  match config.validate sequenceLength embeddingWidth with
  | .error message =>
      let shape := batchShape ++ [sequenceLength, embeddingWidth]
      pure <| nn.Sequential.invalid
        shape shape "SinusoidalPositionalEncoding" message
  | .ok () =>
      pure <| nn.Sequential.sinusoidalPositionalEncoding batchShape
        (sequenceLength := sequenceLength) (embeddingWidth := embeddingWidth) config

/-- Build deterministic rotary positional encoding for multi-head sequence features. -/
def rope (batchShape : Shape := []) {sequenceLength headWidth : Nat}
    (config : RoPE.Config := {}) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, headWidth])
      (batchShape ++ [sequenceLength, headWidth])) :=
  match config.validate sequenceLength headWidth with
  | .error message =>
      let shape := batchShape ++ [sequenceLength, headWidth]
      pure <| nn.Sequential.invalid shape shape "RoPE" message
  | .ok () =>
      pure <| nn.Sequential.rope batchShape
        (sequenceLength := sequenceLength) (headWidth := headWidth) config

/-- Build learned positional embeddings, consuming a seed only for stochastic initialization. -/
def learnedPositionalEmbedding (batchShape : Shape := [])
    {sequenceLength embeddingWidth : Nat}
    (config : LearnedPositionalEmbedding.Config := {}) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, embeddingWidth])
      (batchShape ++ [sequenceLength, embeddingWidth])) :=
  match config.validate sequenceLength embeddingWidth with
  | .error message =>
      let shape := batchShape ++ [sequenceLength, embeddingWidth]
      pure <| nn.Sequential.invalid
        shape shape "LearnedPositionalEmbedding" message
  | .ok () =>
      withInitializationSeed config.init fun positionSeed =>
        pure <| nn.Sequential.learnedPositionalEmbedding batchShape
          (sequenceLength := sequenceLength) (embeddingWidth := embeddingWidth)
          config (positionSeed := positionSeed)

/--
Build layer normalization over the trailing axes `normalized`.

Each block over `normalized` uses its own mean and variance. Scale and bias have shape
`normalized` and are shared across the leading axes, starting at one and zero. `eps` is added to
the variance before taking its square root. Setting `bias := false` keeps only the scale, and
setting `affine := false` removes both parameters. PyTorch analogue:
`torch.nn.LayerNorm(normalized)`, whose `elementwise_affine` is `affine`.

The rational `eps` must remain positive and finite after conversion to the execution scalar.
The default can round to zero in tiny formats, producing NaNs on constant rows in a typed graph.
Validation checks rational positivity only. Choose a representable positive value with `eps`.
For three exponent bits and two fraction bits, `(eps := (1 / 16 : Rat))` is such a value.

Example:
```lean
-- Normalizes each of the 16 rows over its 64 features, the Transformer convention.
def model : nn.Builder (nn.Sequential [16, 64] [16, 64]) :=
  nn.layerNorm [16] (normalized := [64])

-- Normalizes each `[16, 64]` sample as a whole, with `[16, 64]` scales and biases.
def wholeSample : nn.Builder (nn.Sequential [8, 16, 64] [8, 16, 64]) :=
  nn.layerNorm [8] (normalized := [16, 64])
```
-/
def layerNorm (batchShape : Shape := []) {normalized : Shape}
    (eps : Rat := 1e-5) (affine bias : Bool := true) :
    Builder (Sequential (batchShape ++ normalized) (batchShape ++ normalized)) :=
  pure <| nn.Sequential.layerNorm batchShape (normalized := normalized) (eps := eps)
    (affine := affine) (bias := bias)

/--
Build RMS normalization over the trailing axes `normalized`.

Each block over `normalized` is divided by `sqrt(mean(x * x) + eps)`, then multiplied by a scale
of shape `normalized`. There is no mean subtraction or bias. The scale starts at one, and
`affine := false` removes it from model state. The default `eps` is `1e-5` for every scalar type.
PyTorch analogue: `torch.nn.RMSNorm(normalized, eps=1e-5)`.

The converted epsilon must remain positive and finite. If it rounds to zero in a tiny format,
zero input can produce NaNs, so pass a representable positive `eps` before lowering the model.
-/
def rmsNorm (batchShape : Shape := []) {normalized : Shape}
    (eps : Rat := 1e-5) (affine : Bool := true) :
    Builder (Sequential (batchShape ++ normalized) (batchShape ++ normalized)) :=
  pure <| nn.Sequential.rmsNorm batchShape (normalized := normalized) (eps := eps)
    (affine := affine)

/--
Build seeded multi-head self-attention with an optional fixed attention mask.

PyTorch analogue when `headWidth = modelWidth / headCount`:
`torch.nn.MultiheadAttention(modelWidth, headCount, bias=False, batch_first=True)` applied as
`mha(x, x, x)`. A `mask` entry `true` lets the query attend to the key, the opposite of a Boolean
`attn_mask`, so the analogue of `mask` is `attn_mask=~mask`.

Example:
```lean
-- Two heads of width 4 give an internal attention width of 8, which here matches the model
-- width. The two are independent, so `headCount * headWidth` may differ from it.
def model : nn.Builder (nn.Sequential [4, 8] [4, 8]) :=
  nn.multiheadAttention { headCount := 2, headWidth := 4 }
    (sequenceLength := 4) (modelWidth := 8)

-- The causal mask is an argument of its own: its type carries the sequence length, which
-- `MultiheadAttention.Config` does not.
def causal : nn.Builder (nn.Sequential [4, 8] [4, 8]) :=
  nn.multiheadAttention { headCount := 2, headWidth := 4 }
    (mask := some (TorchLean.Attention.causalMask 4)) (sequenceLength := 4) (modelWidth := 8)
```
-/
def multiheadAttention {sequenceLength modelWidth : Nat}
    (config : MultiheadAttention.Config)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth])) :=
  match config.validate sequenceLength modelWidth with
  | .error message =>
      let shape := batchShape ++ [sequenceLength, modelWidth]
      pure <| nn.Sequential.invalid shape shape "MultiHeadAttention" message
  | .ok () =>
      let projectionWidth := config.headCount * config.headWidth
      let (projectionInitialization, outputInitialization) :=
        Layer.MultiheadAttention.initializations modelWidth projectionWidth config.weightInit?
          config.outputWeightInit?
      withInitializationSeed projectionInitialization fun queryWeightSeed =>
        withInitializationSeed projectionInitialization fun keyWeightSeed =>
          withInitializationSeed projectionInitialization fun valueWeightSeed =>
            withInitializationSeed outputInitialization fun outputWeightSeed =>
              withDropoutSeed config.dropout? fun dropoutSeed =>
                pure <| nn.Sequential.multiheadAttention batchShape
                  (sequenceLength := sequenceLength) (modelWidth := modelWidth)
                  config
                  (queryWeightSeed := queryWeightSeed)
                  (keyWeightSeed := keyWeightSeed)
                  (valueWeightSeed := valueWeightSeed)
                  (outputWeightSeed := outputWeightSeed)
                  (mask := mask) (dropoutSeed := dropoutSeed)

/--
Build one seeded Transformer encoder layer, optionally applying a fixed attention mask: one layer
whose forward pass is `Transformer.EncoderLayer.forward` (`TorchLean.NN.Models.Transformer`) of
the parameters in its state, the program of the specification and of `Transformer.forward`.

The seeds are drawn in this order: the query, key, value and output weights of the attention, the
weights of the first and second affine maps of the feed-forward network, then with
`config.gatedFeedForward` the gate's weight. The dropout keys follow: the attention output and the
feed-forward output, then the attention probabilities and the hidden feed-forward units. Biases
start at zero and draw no seed.

PyTorch analogue: `torch.nn.TransformerEncoderLayer(modelWidth, headCount, feedForwardWidth)` with
`batch_first=True`, `norm_first=normalizeFirst`, `dropout=0.0` and
`activation=nn.GELU(approximate='tanh')`. The defaults here are post-normalization, GELU in its
tanh approximation, no dropout and no attention biases, where PyTorch's are ReLU, dropout `0.1`
and attention biases.

The layer is built for every configuration. Its check `config.validateFor sequenceLength
modelWidth` runs in `Sequential.validate` and before the runtime allocates state, so an invalid
configuration fails with that check's message.

Example:
```lean
-- Pre-norm block, GELU feed-forward, no dropout: attention and feed-forward are each wrapped in
-- a residual connection, so the input and output shapes agree.
def model : nn.Builder (nn.Sequential [16, 64] [16, 64]) :=
  nn.transformerEncoderLayer
    { headCount := 4
      headWidth := 16
      feedForwardWidth := 256
      normalizeFirst := true }
    (sequenceLength := 16) (modelWidth := 64)
```
-/
def transformerEncoderLayer {sequenceLength modelWidth : Nat}
    (config : TransformerEncoderLayer.Config)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth])) :=
  let (projectionInitialization, outputInitialization) :=
    Layer.MultiheadAttention.initializations modelWidth (config.headCount * config.headWidth)
      config.weightInit? config.residualInit?
  let firstInitialization :=
    config.weightInit?.getD (.xavierUniform modelWidth config.feedForwardWidth)
  let secondInitialization :=
    (config.residualInit?.orElse fun _ => config.weightInit?).getD
      (.xavierUniform config.feedForwardWidth modelWidth)
  withInitializationSeed projectionInitialization fun queryWeightSeed =>
    withInitializationSeed projectionInitialization fun keyWeightSeed =>
      withInitializationSeed projectionInitialization fun valueWeightSeed =>
        withInitializationSeed outputInitialization fun outputWeightSeed =>
          withInitializationSeed firstInitialization fun firstWeightSeed =>
            withInitializationSeed secondInitialization fun secondWeightSeed =>
              -- The gate draws a seed only when there is one; `.zeros` draws none.
              withInitializationSeed
                  (if config.gatedFeedForward then firstInitialization else .zeros)
                  fun gateWeightSeed =>
                withDropoutSeed config.dropout? fun attentionDropoutSeed =>
                  withDropoutSeed config.dropout? fun feedForwardDropoutSeed =>
                    withDropoutSeed config.attentionDropout?
                        fun attentionProbabilityDropoutSeed =>
                      withDropoutSeed config.feedForwardDropout?
                          fun feedForwardHiddenDropoutSeed =>
                        pure <| nn.Sequential.transformerEncoderLayer batchShape
                          (sequenceLength := sequenceLength) (modelWidth := modelWidth) config
                          queryWeightSeed keyWeightSeed valueWeightSeed outputWeightSeed
                          firstWeightSeed secondWeightSeed gateWeightSeed
                          attentionDropoutSeed feedForwardDropoutSeed mask
                          attentionProbabilityDropoutSeed feedForwardHiddenDropoutSeed

/--
Build a stack of `config.layerCount` Transformer encoder layers (`nn.transformerEncoderLayer`) with
an optional attention mask. Each layer draws its own seeds, and zero layers give the identity. The
stack is built for every configuration and carries the check
`config.layer.validateFor sequenceLength modelWidth`, so an empty stack rejects the settings its
layers would reject. PyTorch analogue:
`torch.nn.TransformerEncoder(layer, num_layers=config.layerCount)`.
-/
def transformerEncoder {sequenceLength modelWidth : Nat}
    (config : TransformerEncoder.Config)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sequenceLength, modelWidth])
      (batchShape ++ [sequenceLength, modelWidth])) :=
  let shape := batchShape ++ [sequenceLength, modelWidth]
  let rec
    /-- A stack of the given number of transformer blocks, the identity for `0`. -/
    buildLayers : Nat → Builder (Sequential shape shape)
      | 0 => pure <| Sequential.id shape
      | remaining + 1 => do
          let current ← transformerEncoderLayer config.layer (mask := mask)
            (batchShape := batchShape)
            (sequenceLength := sequenceLength) (modelWidth := modelWidth)
          let rest ← buildLayers remaining
          pure <| compose current rest
  do
    let layers ← buildLayers config.layerCount
    pure <| Sequential.withValidation (config.layer.validateFor sequenceLength modelWidth) layers

/--
Build dropout with probability `p`, which must be finite and in $[0, 1]$. A seed is drawn only
for $0 < p < 1$, the values whose training mask is random. PyTorch analogue: `torch.nn.Dropout(p)`.

Example:
```lean
-- Dropout is applied in training mode and is the identity in eval mode; the trainer sets the
-- mode.
def model : nn.Builder (nn.Sequential [64] [64]) :=
  nn.dropout 0.1
```
-/
def dropout {shape : Shape} (p : Float) : Builder (Sequential shape shape) :=
  if functional.isInUnitInterval p then
    withDropoutSeed (some p) fun seed =>
      pure <| nn.Sequential.dropout (s := shape) p (seed := seed)
  else
    pure <| nn.Sequential.invalid shape shape "Dropout"
      s!"Dropout: probability must be finite and in [0, 1], got {p}"

/-- Build a seeded convolution, activation, and optional dropout block. -/
def convBlock {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : ConvBlock.Config d)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim config.convolution.outChannels
          ((config.convolution.convOutputSpatial spatial).to Shape)))) :=
  match config.validate inChannels spatial (kind := "ConvBlock") with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
        (batchShape ++
          (Shape.dim config.convolution.outChannels
            ((config.convolution.convOutputSpatial spatial).to Shape)))
        "ConvBlock" message
  | .ok () =>
      withInitializationSeed (config.convolution.kernelInit inChannels) fun kernelSeed =>
        withDropoutSeed config.dropout? fun dropoutSeed =>
          pure <| nn.Sequential.convBlock batchShape spatial config kernelSeed dropoutSeed

/-- Build the seeded convolution blocks `config.leading` and `config.block`, followed by max or
average pooling as `config.poolKind` selects. -/
def convPoolBlock {d : Nat} {inChannels : Nat}
    (spatial : Tensor Nat [d]) (config : ConvPoolBlock.Config d)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
      (batchShape ++
        (Shape.dim config.block.convolution.outChannels
          ((config.outputSpatial spatial).to Shape)))) :=
  let rec
    /-- The blocks `leading` on `channels` channels of extents `spatial`, then `config.block`. -/
    convolutions (channels : Nat) (spatial : Tensor Nat [d]) (leading : List (ConvBlock.Config d)) :
        Builder (Sequential
          (batchShape ++ (Shape.dim channels (spatial.to Shape)))
          (batchShape ++
            (Shape.dim config.block.convolution.outChannels
              ((config.block.convolution.convOutputSpatial
                (leading.foldl (fun spatial block => block.convolution.convOutputSpatial spatial)
                  spatial)).to Shape)))) :=
      match leading with
      | [] => convBlock spatial config.block batchShape
      | block :: remaining => do
          let first ← convBlock (inChannels := channels) spatial block batchShape
          let rest ← convolutions block.convolution.outChannels
            (block.convolution.convOutputSpatial spatial) remaining
          pure <| compose first rest
  match config.validate inChannels spatial (kind := "ConvPoolBlock") with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ (Shape.dim inChannels (spatial.to Shape)))
        (batchShape ++
          (Shape.dim config.block.convolution.outChannels
            ((config.outputSpatial spatial).to Shape)))
        "ConvPoolBlock" message
  | .ok () => do
      let blocks ← convolutions inChannels spatial config.leading
      let pool ← match config.poolKind with
        | .avg countIncludePad =>
            avgPool (config.convSpatial spatial) config.pooling batchShape
              (countIncludePad := countIncludePad)
        | _ => maxPool (config.convSpatial spatial) config.pooling batchShape
      pure <| compose blocks pool

/--
Build a multilayer perceptron over any `batchShape`.

Each hidden width contributes a linear layer followed by the configured activation and optional
dropout. Initialization seeds come from the surrounding `Builder` seed stream.

Example:
```lean
-- `16 -> 32 -> 32 -> 1`, ReLU between hidden layers, dropout after each one.
def model : nn.Builder (nn.Sequential [16] [1]) :=
  nn.mlp 16 1 { hiddenWidths := [32, 32], activation := relu, dropout? := some 0.1 }
```
-/
def mlp (inputWidth outputWidth : Nat) (config : MLP.Config := {})
    (batchShape : Shape := []) :
    Builder
      (Sequential
        (batchShape ++ [inputWidth])
        (batchShape ++ [outputWidth])) :=
  let rec
    /-- Linear layers from `currentWidth` through `hiddenWidths` to `outputWidth`, with the
    activation and the optional dropout after each hidden layer. -/
    buildStages (currentWidth : Nat) (hiddenWidths : List Nat) :
        Builder
          (Sequential
            (batchShape ++ [currentWidth])
            (batchShape ++ [outputWidth])) :=
      match hiddenWidths with
      | .nil => linear currentWidth outputWidth (batchShape := batchShape)
      | .cons hiddenWidth remainingWidths => do
          let affine ← linear currentWidth hiddenWidth (batchShape := batchShape)
          let hiddenShape := batchShape ++ [hiddenWidth]
          let activated : Sequential hiddenShape hiddenShape :=
            Sequential.fromLayer
              (Layer.activation config.activation)
          let stage : Sequential
              (batchShape ++ [currentWidth]) hiddenShape :=
            compose affine activated
          let stage ←
            match config.dropout? with
            | none => pure stage
            | some probability => do
                let dropped ← dropout (shape := hiddenShape) probability
                pure <| compose stage dropped
          let rest ← buildStages hiddenWidth remainingWidths
          pure <| compose stage rest
  match config.validate inputWidth outputWidth with
  | .error message =>
      pure <| nn.Sequential.invalid
        (batchShape ++ [inputWidth])
        (batchShape ++ [outputWidth])
        "MLP"
        message
  | .ok () => buildStages inputWidth config.hiddenWidths

/--
A model built from `builder` with a seed drawn at run time.

`nn.Sequential` lives in `Type 1`, so `IO` cannot return it directly. The record stores only the
drawn seed. Because `builder` is deterministic, `Built.model` recovers the same model every time.
`Built builder` lives in `Type`, so it can be returned from `IO` and stored in ordinary records.
-/
structure Built {σ τ : Shape} (builder : Builder (Sequential σ τ)) : Type where
  /-- The initialization seed drawn for this model. -/
  seed : Nat

/-- The model determined by a `Built` value. -/
def Built.model {σ τ : Shape} {builder : Builder (Sequential σ τ)} (built : Built builder) :
    Sequential σ τ :=
  build built.seed builder

/--
Draw the next seed of the global seed stream for `builder` and return it as an `IO` value.
`(← nn.buildIO builder).model` is the model built from that seed, and `Random.manualSeed` resets
the stream, as `torch.manual_seed` does.
-/
def buildIO {σ τ : Shape} (builder : Builder (Sequential σ τ)) : IO (Built builder) := do
  let seed ← Random.nextSeedGlobal
  pure ⟨seed⟩


end nn


end TorchLean

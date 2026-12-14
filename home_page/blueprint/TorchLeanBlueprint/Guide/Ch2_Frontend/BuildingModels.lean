import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: layers, sequential composition, parameter layout and model constructors. -/

#doc (Manual) "Models" =>
%%%
tag := "building-models"
file := "Models"
%%%

A TorchLean model is a typed map between tensor shapes, built from layers. `nn.Layer σ τ` is a
layer from inputs of shape `σ` to outputs of shape `τ`. It describes its state (the ordered shapes
of its parameters and persistent buffers) together with an initialization plan and a role for each
state tensor, and it carries an execution-polymorphic forward program. `nn.Sequential σ υ`
composes layers whose shapes agree. An `nn.Builder` threads initialization seeds, and
`nn.build seed` runs it to produce a model.

Convolutional networks, transformer encoder layers, masked reconstruction and low-rank adapters
are built on the same interface. We compare their parameter shapes with PyTorch's
{Informal.citep pytorch2019}[]. Equal parameter counts are a useful first check, but only the
individual shapes show that two definitions store the same parameters in the same orientation.

# Layers

If $`f:s_0\to s_1` and $`g:s_1\to s_2`, the composite $`g\circ f` is defined because the shapes
agree at $`s_1`. TorchLean records both shapes of a layer in its type, `nn.Layer input output`, and
`nn.Sequential input output` records the endpoints of a chain. A mismatch between adjacent layers
is therefore a type error, found before any weights exist. The check compares dimensions, not
element counts: a vector of shape `[8]` and a matrix of shape `[2, 4]` hold the same number of
values, and converting one into the other takes an explicit reshape.

A layer is a structure with the fields below. The first five belong to `StateSpec`, the state
description that layers and models share; `bufferEffect` and `forward` are specific to layers.
The builder supplies a seed for the initialization plan.

:::table +header
*
  * Field
  * Meaning
*
  * `kind`
  * the name printed in model summaries
*
  * `stateShapes`
  * the ordered shapes of parameters and persistent buffers
*
  * `init`
  * the initialization plan of that shape list: a seeded scheme or a supplied Float tensor for each
*
  * `roles`
  * one role for each entry of `stateShapes`: trainable, frozen or a buffer
*
  * `validateConfig`
  * value-level checks, such as a valid dropout probability, before runtime allocation or lowering
*
  * `bufferEffect`
  * what a training forward does to the buffers, such as updating running statistics
*
  * `forward`
  * the execution-polymorphic tensor program from `σ` to `τ`
:::

The forward program takes the layer's state followed by its input: its input shape list is
`stateShapes ++ [σ]`, and its output has shape `τ`. Because the initializer and the forward program
are indexed by the same shape list, exchanging two state entries of different shapes is a type
error. Exchanging two entries of equal shape is not, and the layer's implementation has to get
that order right.

`validateConfig` covers conditions that equality of shapes does not express. A dropout layer
preserves its input shape whatever its probability, so a probability outside $`[0,1]` has to be
rejected by a value-level check. Similarly, the state layout fixes where a running statistic is
stored, and `bufferEffect` specifies how a training forward updates it. The fields separate three
obligations: the dimensions compose, the configuration values are valid, and the forward program
reads its state in the intended order.

A layer that is simpler to write as a function on references does not need the structure spelled
out. `nn.Layer.ofForward kind shapes init body` takes the state shapes, their initial tensors and
the forward as a function of the state references and the input, and gives the layer, the same in
both modes and without a buffer effect. A learned tensor that is not a weight of a library layer,
such as Perceiver's latents or ConvNeXt's layer scale, is state of such a layer.

For a linear layer from two inputs to one output, the state is a weight matrix and a bias vector:

```lean (name := bmTiny)
def bmTiny (seed : Nat) : nn.Sequential [2] [1] :=
  nn.build seed nn.Sequential![nn.linear 2 1]

#eval (bmTiny 2026).stateShapes
```
```leanOutput bmTiny (whitespace := lax)
[[1, 2], [1]]
```

The weight comes first, stored as $`[\mathrm{out},\mathrm{in}]`, followed by the bias. Roles are
assigned per state tensor, not per scalar: this layer has three scalar parameters but two roles,
one for each entry of the shape list and in the same order. A large matrix therefore needs one
role, not one per coordinate.

```lean (name := bmGrad)
#eval Pack.toArray (bmTiny 2026).roles
```
```leanOutput bmGrad (whitespace := lax)
#[TorchLean.StateRole.trainable, TorchLean.StateRole.trainable]
```

Both tensors are trainable. A frozen embedding table (`frozen`) or a batch-norm running statistic
(`buffer`) stays in the shape list but receives no gradient. It is still state that the module owns
and that a checkpoint must store, which is why the roles form a separate pack over the full shape
list rather than a shorter list of trainable shapes.

`nn.Sequential` is an inductive type with two constructors:

```
-- The shared τ makes the first layer output exactly the
-- next sequence input.
inductive Sequential : Shape → Shape → Type 1
  | id (s : Shape) : Sequential s s
  | cons : nn.Layer σ τ → Sequential τ υ → Sequential σ υ
```

The middle shape `τ` appears in both arguments of `cons`, and this is the check that
`nn.Sequential!` performs. The macro saves syntax; it does not weaken the type.

# Models and Modules

`nn.Sequential` is an immutable model definition. It contains the checked composition, the
parameter layout, the initializers and the forward program, and it holds no mutable weights. The
value that proofs and graph lowering receive is an ordinary Lean value.

Runtime code instantiates the definition as a module:

```
let checked := (← nn.buildIO model).model
let module ← nn.Module.instantiate checked { backend := .maintained .cpu }
let trainingOutput ← module.forward input
module.eval
let evaluationOutput ← module.forward input
```

An instantiated module owns the parameters, the persistent buffers and the train/eval mode, and it
starts in training mode. `forward` runs without a backward tape and uses the current mode. Passing
`(mode := some nn.Mode.eval)` selects evaluation for one call without changing the stored mode.
Instantiation uses native `Float32` by default; code that needs another executable or proof-facing
scalar type selects it with `(α := ...)`. `nn.Sequential.lowerToTypedGraph` and the proof-facing
interpretations take the immutable `checked` value.

We keep these two apart deliberately. If an `nn.Sequential` or `nn.Layer` could be mutated, the
meaning of a lowered graph would depend on hidden state. Mutation belongs to the instantiated
`nn.Module`, and the definition passed to lowering and proofs stays fixed.

For a linear/ReLU MLP, training and evaluation compute the same function. Dropout and
normalization depend on the mode, and `module.eval` changes their behavior without replacing the
weights.

# Embeddings and Bounded Indices

Token models take integer indices rather than floating-point tensors. Raw identifiers arrive as a
`Tensor Nat`, and `Tensor.checkIndices` converts them to bounded indices in one checked step:

```lean (name := bmIndices)
/-- Three token identifiers for a five-word vocabulary. -/
def bmRawIds : Tensor Nat [1, 3] := [[0, 2, 4]]

def bmBadIds : Tensor Nat [1, 3] := [[0, 2, 9]]

#eval (Tensor.checkIndices 5 bmRawIds).isOk
```
```leanOutput bmIndices (whitespace := lax)
true
```

An identifier outside the vocabulary is rejected with a message. It is neither clamped nor
wrapped:

```lean (name := bmBadIndices)
-- 9 is not an element of Fin 5.
#eval
  match Tensor.checkIndices 5 bmBadIds with
  | .error message => message
  | .ok _ => "accepted"
```
```leanOutput bmBadIndices (whitespace := lax)
"tensor contains an index outside the valid range [0, 5)"
```

After the check, the identifiers have type `Tensor (Fin 5) [1, 3]`, so an embedding lookup cannot
receive an out-of-range row. An embedding table is built like any other model, and its type
records the whole lookup:

```lean (name := bmEmbedding)
-- Five rows of width three; each token selects one row.
def bmTable := nn.build 2026 (nn.embedding 5 3)

#check bmTable.toIndexedModel [1, 3]
```
```leanOutput bmEmbedding (whitespace := lax)
bmTable.toIndexedModel [1, 3] :
  nn.IndexedModel [1, 3] ([1, 3] ++ [3])
    (Fin 5)
```

Token identifiers of shape `[1, 3]` map to vectors of shape `[1, 3, 3]`, and the index type is
`Fin 5`, so the vocabulary bound is part of the model type. In runtime code:

```
let table := nn.build 2026 <| nn.embedding vocab embedDim
let tokenShape := [batch, seqLen]
let tokenIds ← Tensor.checkIndices vocab rawTokenIds
let module ←
  nn.Module.create (table.toIndexedModel tokenShape) { backend := .maintained .cpu }
let vectors ← module.run Pack.nil (Pack.singleton tokenIds) (mode := some .eval)
```

Repeated identifiers select the same row, so their contributions accumulate into the same row of
the weight gradient. Fresh tables use a seeded normal sampler with the standard-normal
initialization convention of `torch.nn.Embedding`; equal distributions do not mean equal
generated values. Architectures may replace that default (GPT-2 uses its smaller initialization
scale).

A table can also start from an existing weight tensor:

```
-- `freeze := true` gives the weight the `frozen` role;
-- the lookup is unchanged.
let table := nn.Embedding.fromWeight weight
let frozenTable := nn.Embedding.fromWeight weight (freeze := true)
```

The type of `weight` fixes the vocabulary size and the embedding width. The first table takes part
in reverse mode. The second remains part of the module state but receives no parameter gradient
(the `frozen` role from the field table above). Embedding modules use dense row lookup with
scatter-add gradients. Options that change PyTorch's forward or backward semantics, such as
`padding_idx`, `max_norm`, frequency-scaled gradients and sparse gradients, need their own checked
definitions and are not accepted as ignored flags.

# Multilayer Perceptrons

A two-layer MLP with a ReLU between the linear layers, with the hidden width as an argument, keeps
the external shapes `[2] → [1]` fixed while its internal layout varies:

```lean (name := bmMlp)
/-- A `2 → width → 1` ReLU MLP. -/
def bmMlp (width : Nat) :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 width,
    nn.op .relu,
    nn.linear width 1
  ]

#eval nn.printSummary (nn.build 2026 (bmMlp 8))
```
```leanOutput bmMlp (whitespace := lax)
Sequential: [2] -> [1], layers=3, params=33, state=33
  [0] Linear(2, 8): [2] -> [8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [8] -> [8] params=0, state=0 []
  [2] Linear(8, 1): [8] -> [1] params=9, state=9 [[1, 8], [1]]
```

`nn.printSummary` corresponds to `print(model)` together with `torchinfo.summary`. It reads the
immutable definition, so no module is instantiated. The chain of shapes is:

```
input [2]
  -> linear 2 8
hidden [8]
  -> relu
hidden [8]
  -> linear 8 1
output [1]
```

ReLU preserves the shape and has no parameters (`[8] -> [8]`, `params=0` in the summary). Both
linear layers change the last axis. The macro checks that the chain composes and returns one
`Sequential [2] [1]`.

The parameters follow PyTorch's linear-layer layout:

$$`
W:\operatorname{Tensor}\;\alpha\;[\mathrm{out},\mathrm{in}],
\qquad
b:\operatorname{Tensor}\;\alpha\;[\mathrm{out}].
`

The summary therefore lists the shapes $`[8,2]`, $`[8]`, $`[1,8]`, $`[1]`, with total:

$$`8\cdot2+8+1\cdot8+1=33`.

`torch.nn.Sequential(nn.Linear(2,8), nn.ReLU(), nn.Linear(8,1))` reports the same total:

```
mlp params      : 33
```

The totals agree because both models store a weight and a bias of the same dimensions for each
linear layer. The individual shapes also confirm the orientation of the weights, which a matching
total alone would not; the transformer comparison below is a case where a bias convention makes
the totals differ.

Changing the width changes the layout:

```lean (name := bmMlp16)
#eval nn.printSummary (nn.build 2026 (bmMlp 16))
```
```leanOutput bmMlp16 (whitespace := lax)
Sequential: [2] -> [1], layers=3, params=65, state=65
  [0] Linear(2, 16): [2] -> [16] params=48, state=48 [[16, 2], [16]]
  [1] relu: [16] -> [16] params=0, state=0 []
  [2] Linear(16, 1): [16] -> [1] params=17, state=17 [[1, 16], [1]]
```

$`16\cdot2+16+16+1=65`, and PyTorch's `Linear(2,16)`/`Linear(16,1)` stack also reports `65`.
For hidden width $`h`, the first layer has $`2h+h` parameters and the second $`h+1`, so the
total is $`4h+1`: widths `2`, `16` and `64` give `9`, `65` and `257`. Inserting another hidden
`linear` and `relu` pair keeps the external map $`[2] \to [1]` and changes the internal shape chain
and the parameters.

Parameter order is part of the model's type. The state is a dependent pack over the ordered shape
list (`TensorPack α shapes`, described on the {ref "tensors-shapes"}[tensor page]), so a pack with
the two bias tensors exchanged does not have the expected type. Running the model at another scalar
type `α` keeps the same architecture and the same parameter order.

# Composition Errors

TorchLean reports two kinds of mistakes in a model definition, at different times. A layer whose
input width does not match the previous output breaks composition, so it is a type error:

```lean +error -keep (name := bmMiddle)
def bmMiddle :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.linear 9 4,
    nn.op .relu,
    nn.linear 4 1
  ]
```
```leanOutput bmMiddle (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [9], but layer 1 outputs [8].
Change layer 2's input shape or insert a layer that converts [8] to [9].
```

The message names both layers and both shapes. It is reported when the definition elaborates,
before any data, parameters or device exist. The {ref "torchlean-api"}[TorchLean API page] shows
the same error at the last layer.

An insertion whose shapes compose is accepted:

```lean (name := bmWider)
def bmWider :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.linear 8 8,
    nn.op .relu,
    nn.linear 8 1
  ]

#eval nn.printSummary (nn.build 2026 bmWider)
```
```leanOutput bmWider (whitespace := lax)
Sequential: [2] -> [1], layers=4, params=105, state=105
  [0] Linear(2, 8): [2] -> [8] params=24, state=24 [[8, 2], [8]]
  [1] Linear(8, 8): [8] -> [8] params=72, state=72 [[8, 8], [8]]
  [2] relu: [8] -> [8] params=0, state=0 []
  [3] Linear(8, 1): [8] -> [1] params=9, state=9 [[1, 8], [1]]
```

The summary shows a different architecture: an extra weight matrix and bias, 105 parameters
instead of 33, and two consecutive linear layers with no activation between them. A composite of
affine maps is affine, so those two layers have the expressive power of one. Shape checking rules
out malformed composition. It does not decide whether two well-shaped networks are equivalent, or
whether an architecture suits a learning problem.

The two affine layers collapse to one only in exact arithmetic. Training the two factors
separately is a different parameterization with different optimizer state, and rounded evaluation
can depend on the order of operations.

Mistakes of the second kind concern arithmetic on shapes rather than composition, such as a kernel
larger than its input. The configuration validator reports them, as described under
*Geometry Validation* below.

# Parameter Initialization

A model definition describes how its parameters are created, and `nn.build` supplies the seed. The
initial values are ordinary data:

```lean (name := bmInit)
#eval (bmTiny 2026).initState
```
```leanOutput bmInit (whitespace := lax)
[[1, 2]: [[-0.616737, 0.962068]], [1]: [0.000000]]
```

Each entry is printed with its shape. The weight is drawn from the layer's initialization scheme
and the bias starts at exactly zero. PyTorch's default `Linear` bias is drawn from a uniform
distribution instead, so equal parameter counts do not imply equal initializers. With another
seed:

```lean (name := bmInit1)
#eval (bmTiny 1).initState
```
```leanOutput bmInit1 (whitespace := lax)
[[1, 2]: [[-1.225729, -0.830849]], [1]: [0.000000]]
```

The weights change and the bias stays zero. Both results are reproducible: the seed is an argument,
not the position of a global generator that other code can advance, so evaluating `bmTiny 2026`
again returns the first pair. Changing only the seed is a controlled experiment. A seed recorded in
a log determines the starting point only together with the architecture, the initializer settings
and the library version.

A trainer takes the seed through its configuration, next to the objective and the optimizer, so the
same architecture can be initialized at another seed without changing the layer list:

```
def trainer (seed : Nat) :=
  Trainer.create model
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := seed }
```

# Leading Axes and Shared Parameters

`nn.linear` acts on the last axis and preserves the leading ones. The leading shape is an argument
of the layer, so a model on a fixed batch is obtained by passing that prefix, not by reshaping the
data:

```lean (name := bmBatched)
def bmBatched (batch : Nat) :
    nn.Builder
      (nn.Sequential [batch, 2] [batch, 1]) :=
  nn.Sequential![
    nn.linear 2 8 [batch],
    nn.op .relu,
    nn.linear 8 1 [batch]
  ]

#eval nn.printSummary (nn.build 2026 (bmBatched 4))
```
```leanOutput bmBatched (whitespace := lax)
Sequential: [4, 2] -> [4, 1], layers=3, params=33, state=33
  [0] Linear(2, 8): [4, 2] -> [4, 8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [4, 8] -> [4, 8] params=0, state=0 []
  [2] Linear(8, 1): [4, 8] -> [4, 1] params=9, state=9 [[1, 8], [1]]
```

The per-layer shapes carry the prefix while the parameter count stays at `33`. The same four
parameter tensors apply to every row of the batch, and during training the contributions of all
rows accumulate into their gradients.

The prefix has to be passed to each parameterized layer. It is an ordinary argument with default
`[]`, filled in before composition is checked, so leaving it out of one layer produces the
composition error of the previous section.

`nn.linear` does not treat the prefix as a batch axis in particular. It can be `[time]`,
`[batch, time]` or any shape of higher rank; the shape contract of the operation is

$$`
[\ldots,\mathrm{inFeatures}]
\longrightarrow
[\ldots,\mathrm{outFeatures}].
`

This is how PyTorch's linear layer treats leading dimensions, with the shape map recorded in the
Lean type. `Data.batch` on the {ref "datasets-loaders"}[data page] stacks per-sample tensors into
items whose shape begins with the batch size.

# Convolutional Networks

Convolution layers are generic in the number of spatial dimensions. A batch of images has shape
`[batch, channels, height, width]` and a batch of signals `[batch, channels, length]`; the same
`nn.conv` takes two kernel sizes for the first and one for the second. Transposed convolution,
pooling and channel normalization also take their rank from the number of spatial dimensions.

`nn.CNN.Config` specifies the input channels and spatial extents, the feature stages and the number
of classes. The configuration below has three input channels, one convolution with four filters
and one pooling step, so its classifier width can be checked by hand:

```lean (name := bmCnn)
/-- Four filters followed by two-by-two pooling. -/
def bmCnnStage : nn.ConvPoolBlock.Config 2 :=
  { block :=
      { convolution :=
          { outChannels := 4, kernel := ![3, 3] } }
    pooling :=
      { kernel := ![2, 2], stride := ![2, 2] } }

/-- Three channels, 8 by 8, one stage, ten classes. -/
def bmCnnConfig : nn.CNN.Config 2 :=
  { inChannels := 3
    spatial := [8, 8]
    stages := [bmCnnStage]
    classCount := 10 }

#eval nn.printSummary
  (nn.build 2026 (nn.cnn bmCnnConfig [1]))
```
```leanOutput bmCnn (whitespace := lax)
Sequential: [1, 3, 8, 8] -> [1, 10], layers=5, params=482, state=482
  [0] Conv(rank=2, in=3, out=4): [1, 3, 8, 8] -> [1, 4, 6, 6]
    params=112, state=112 [[4, 3, 3, 3], [4]]
  [1] ReLU: [1, 4, 6, 6] -> [1, 4, 6, 6] params=0, state=0 []
  [2] MaxPool(rank=2): [1, 4, 6, 6] -> [1, 4, 3, 3]
    params=0, state=0 []
  [3] reshape: [1, 4, 3, 3] -> [1, 36] params=0, state=0 []
  [4] Linear(36, 10): [1, 36] -> [1, 10]
    params=370, state=370 [[10, 36], [10]]
```

Every number in the summary is determined by the configuration. The kernel has shape
$`4\times3\times3\times3` (four filters over three input channels with a $`3\times3` window), and
with one bias per filter the layer has $`108+4=112` parameters. The spatial extents shrink twice,
and each step can be evaluated on its own:

```lean (name := bmGeom)
#eval bmCnnStage.block.convolution.convOutputSpatial
  bmCnnConfig.spatial
```
```leanOutput bmGeom (whitespace := lax)
[6, 6]
```

```lean (name := bmGeom2)
-- Pooling acts on the convolution's output extents.
#eval bmCnnStage.pooling.poolOutputSpatial
  (bmCnnStage.block.convolution.convOutputSpatial
    bmCnnConfig.spatial)
```
```leanOutput bmGeom2 (whitespace := lax)
[3, 3]
```

An unpadded $`3\times3` convolution with unit stride takes $`8` to $`8-3+1=6`, and $`2\times2`
pooling with stride two takes $`6` to $`3`. The classifier head therefore sees
$`4\cdot3\cdot3=36` features and has $`10\cdot36+10=370` parameters, for a total of $`482`. The
same network in PyTorch,
`Sequential(Conv2d(3,4,3), ReLU(), MaxPool2d(2,2), Flatten(), Linear(36,10))`, reports:

```
cnn params      : 482
cnn out shape   : [1, 10]
```

Both the parameter count and the output shape agree. Comparing the two is a quick check whenever a
layer's convention is in doubt.

With several stages, each stage consumes the channels and spatial grid produced by the previous
one. Stages can have different widths, kernels, strides and pooling, and the linear head always
consumes the final feature map. An empty `stages` list flattens the input directly into the head,
but the input channels, spatial extents and class count must still be positive. Parameters follow
stage order, then the head's weight and bias.

## Geometry Validation

A convolution can have composable layer types and still produce an empty spatial grid. The
configuration validator checks the computed extents and returns an `Except`:

```lean (name := bmValidOk)
#eval bmCnnConfig.validate
```
```leanOutput bmValidOk (whitespace := lax)
Except.ok ()
```

```lean (name := bmValidBad)
-- A 9 × 9 kernel on an 8 × 8 image.
#eval { bmCnnConfig with
        stages :=
          [{ bmCnnStage with
             block :=
               { convolution :=
                   { outChannels := 4
                     kernel := ![9, 9] } } }]
      }.validate
```
```leanOutput bmValidBad (whitespace := lax)
Except.error "CNN: geometry produced an empty spatial grid"
```

A $`9\times9` kernel on an $`8\times8` image leaves no output pixels, and the validator says so
before any parameter is allocated. A zero class count is rejected the same way, although zero is a
valid `Nat`:

```lean (name := bmValidClasses)
#eval { bmCnnConfig with classCount := 0 }.validate
```
```leanOutput bmValidClasses (whitespace := lax)
Except.error "CNN: class count must be positive"
```

These conditions are inequalities between computed extents. Requiring a proof of them at every call
would force callers to construct proofs for dimensions read from a command line, so the
configuration API reports invalid geometry through `Except`, at the point where those dimensions
enter the program. The resulting layer types still record the computed shapes, and their
composition is still checked by the type checker.

## Training on CIFAR-10

The maintained example trains a convolutional classifier on prepared CIFAR-10 images. Its
configuration and image size differ from the small model above:

```terminal
# Download CIFAR-10, then train for one step on one image.
python3 scripts/datasets/download_example_data.py --cifar10
scripts/lake.sh -Kcuda=false exe torchlean cnn \
  --device cpu --n-total 1 --steps 1 --seed 2026
```

This run exercises data loading, loss evaluation and one parameter update. Its `TrainLog` records
the run; measuring classification accuracy needs predictions on an evaluation set. For reference,
uniform probabilities over ten classes give loss $`\ln 10 \approx 2.303`, but an untrained
classifier need not be uniform. The leading axis of the input is an ordinary tensor prefix that
the layers preserve, not a separate image or batch container.

The source files are:

- {src "TorchLeanExamples/Models/Vision/CNN.lean"}[`TorchLeanExamples/Models/Vision/CNN.lean`]
- {src "TorchLean/NN/Models/CNN.lean"}[`TorchLean/NN/Models/CNN.lean`]
- {src "TorchLean/NN/Models/ResNet.lean"}[`TorchLean/NN/Models/ResNet.lean`].

Residual blocks require the main path and the skip path to return the same shape before the
addition {Informal.citep resnet2016}[]. A projection shortcut is therefore an explicit layer, not
an implicit broadcast at run time.

# Transformer Encoder Layers

A transformer encoder layer {Informal.citep transformer2017}[] acts on tensors of shape

$$`
[\mathrm{batch},\mathrm{sequenceLength},d_{\mathrm{model}}].
`

One layer, small enough to list every parameter shape:

```lean (name := bmBlock)
/-- Two heads of width four over a model width of eight. -/
def bmBlock :
    nn.Builder (nn.Sequential [1, 4, 8] [1, 4, 8]) :=
  nn.transformerEncoderLayer
    { headCount := 2
      headWidth := 4
      feedForwardWidth := 32 }
    (batchShape := [1])
    (sequenceLength := 4) (modelWidth := 8)

#eval nn.printSummary (nn.build 2026 bmBlock)
```
```leanOutput bmBlock (whitespace := lax)
Sequential: [1, 4, 8] -> [1, 4, 8], layers=1, params=840, state=840
  [0] TransformerEncoderLayer(heads=2, headWidth=4, feedForwardWidth=32,
    activation=GELU(approximate='tanh'), normalizeFirst=false, rmsNorm=false, gated=false):
    [1, 4, 8] -> [1, 4, 8] params=840, state=840
    [[8, 8], [8, 8], [8, 8], [8, 8], [8], [8], [32, 8], [32], [8, 32], [8], [8], [8]]
```

The block is a single layer, `Transformer.EncoderLayer.forward`, and its summary row lists the
options: post-norm (`normalizeFirst=false`), LayerNorm rather than RMSNorm, and a feed-forward
network without a gate. The state follows the order of the computation: attention inside a
residual connection, a layer normalization, the position-wise feed-forward network inside another
residual connection, and a second normalization. The four $`8\times8` matrices are the query, key,
value and output projections, followed by the scale and shift of width `8` of the first
normalization. Then come $`[32,8]`, $`[32]`, $`[8,32]`, $`[8]`: the feed-forward network expands
to `32` and projects back, with biases. Last are the scale and shift of the second normalization.

In the attention sublayer, each of the four sequence positions gets query, key and value
representations. The two heads split the projected features into groups of four, attention mixes
positions, and the output projection restores the model width; the residual addition requires that
width to match the eight incoming features. The feed-forward sublayer then acts on each position
separately, from eight features to thirty-two and back. The block can change the representation
substantially while its external shape stays `[1, 4, 8]`.

## Comparison with PyTorch

`torch.nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=32, dropout=0.0)` reports:

```
encoder params  : 872
    self_attn.in_proj_weight [24, 8] 192
    self_attn.in_proj_bias [24] 24
    self_attn.out_proj.weight [8, 8] 64
    self_attn.out_proj.bias [8] 8
    linear1.weight [32, 8] 256
    linear1.bias [32] 32
    linear2.weight [8, 32] 256
    linear2.bias [8] 8
    norm1.weight [8] 8
    norm1.bias [8] 8
    norm2.weight [8] 8
    norm2.bias [8] 8
```

PyTorch reports `872` and TorchLean `840`. The listing locates the difference of $`872-840=32`:
`in_proj_bias` contributes `24` and `out_proj.bias` contributes `8`. This TorchLean configuration
leaves the attention biases disabled, and the PyTorch configuration includes them. The other
parameters match term by term: PyTorch's packed $`[24,8]` query/key/value projection corresponds to
TorchLean's three separate $`[8,8]` matrices ($`192=3\cdot64`), the output projection is $`[8,8]`
in both, and the two feed-forward layers and the two normalizations agree exactly.

Setting `attentionInputBias := true` and `attentionOutputBias := true` adds those 32 parameters to
the TorchLean block. A port must also match the activation, normalization, dropout and mask
choices: equal parameter counts do not establish that the forward computations agree.

## Normalization Order and Masks

The block constructor validates its configuration before allocating any state. A zero sequence
length, model width, head count, head width or feed-forward width is rejected, in the same
`Except` style as the convolutional configuration above. The projection width of the attention
heads may differ from `modelWidth`: it is `headCount * headWidth`, which equals `modelWidth` above
only because we chose two heads of width four.

Post-normalization is the default, as in the original architecture. In the two displays below, $`x`
denotes the input of each stage, and the second stage receives the output of the first:

$$`
x \mapsto \mathrm{LayerNorm}(x + \mathrm{MHA}(x))
\mapsto \mathrm{LayerNorm}(x + \mathrm{FFN}(x)).
`

With `normalizeFirst := true`, each branch normalizes before its learned transformation, the
pre-norm variant used by most later models:

$$`
x \mapsto x + \mathrm{MHA}(\mathrm{LayerNorm}(x))
\mapsto x + \mathrm{FFN}(\mathrm{LayerNorm}(x)).
`

Both variants have the same parameters; only the order of composition changes.

Boolean masks are explicit and have hard-mask semantics: a blocked position has a zero numerator in
the softmax. TorchLean does not replace that operation with a finite additive constant such as
`-1000`. The {ref "bugzoo-catalog"}[BugZoo catalog] runs the mask together with its proof, and
shows what PyTorch returns for a fully masked row.

The maintained transformer example is a complete next-byte language model, not the standalone
encoder layer above. One optimizer step:

```terminal
# Download the tiny-shakespeare corpus, then run one
# optimizer step of the causal next-byte model.
python3 scripts/datasets/download_example_data.py --tiny-shakespeare

scripts/lake.sh exe torchlean transformer \
  --device cpu --steps 1 --log false
```

The recorded run reports:

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
transformer: Causal Transformer next-byte model (device=cpu)
dataset size = 16
mean_loss(before training) = 1.759758
mean_loss(after training) = 1.725778
steps=1 arithmetic=native scalar=Float32 loss=1.759758 -> 1.725778
transformer: ok
```

The first two lines give the arithmetic and the device selected for the run; the
{ref "run-configuration"}[run configuration page] describes how they are chosen. The dataset and
the loss belong to the next-byte training task.

# Other Architectures

KANs, GPT-style language models, vision transformers {Informal.citep vit2021}[], recurrent and
state-space models {Informal.citep mamba2024}[], neural operators {Informal.citep fno2021}[],
autoencoders, diffusion models and reinforcement-learning policies are built on the same shape,
parameter and runtime interfaces, over the same tensor type. `nn.printSummary` inspects models
represented as `nn.Sequential`; indexed token models have their own module interface.

For example, `nn.KAN.Config` records the input and output widths, the hidden widths and a basis
family for the edges. The basis is explicit because a KAN edge applies a learned scalar function
rather than an affine weight. The constructor still returns a seeded model builder that trains
through the same trainer interface.

A Fourier neural operator uses spectral transforms and mode truncation, and its input and output
are ordinary tensors. The Burgers example among the
{ref "model-examples-deep-dive"}[case studies] combines a PDE trajectory dataset, an FNO model, an
exported prediction and a residual artifact that Lean checks.

# Masked Reconstruction

Self-supervised learning changes the training objective more than the tensor representation
{Informal.citep mae2022}[]. In masked reconstruction, part of the input is hidden and the target is
the original input. For a signal of eight readings, a block mask with blocks of width two hides
alternate pairs, and the reconstruction target keeps all eight readings:

```lean (name := bmMask)
def bmSignal : Tensor Float [8] :=
  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

/-- One policy entry per axis: blocks of width two. -/
def bmBlocks : Tensor (Option Nat) [1] := [some 2]

#eval SelfSupervised.BlockMask.apply bmSignal bmBlocks 2 0
```
```leanOutput bmMask (whitespace := lax)
[0.000000, 0.000000, 3.000000, 4.000000,
 0.000000, 0.000000, 7.000000, 8.000000]
```

`some 2` divides the axis into blocks of width two. With period `2` and offset `0`, the blocks
whose index is congruent to zero modulo two are hidden (the first and third). Offset `1` hides the
complement:

```lean (name := bmMask1)
#eval SelfSupervised.BlockMask.apply bmSignal bmBlocks 2 1
```
```leanOutput bmMask1 (whitespace := lax)
[1.000000, 2.000000, 0.000000, 0.000000,
 5.000000, 6.000000, 0.000000, 0.000000]
```

Period `4` hides one block in four, so only the first two readings are hidden:

```lean (name := bmMask4)
#eval SelfSupervised.BlockMask.apply bmSignal bmBlocks 4 0
```
```leanOutput bmMask4 (whitespace := lax)
[0.000000, 0.000000, 3.000000, 4.000000,
 5.000000, 6.000000, 7.000000, 8.000000]
```

An axis marked `none` does not contribute to the block index, so an image policy such as
`[none, some 4, some 4]` applies the same 4-by-4 spatial mask to every channel.

The loss needs to know which coordinates were hidden. That is a separate query against the same
policy, so there is no second convention to keep in sync:

```lean (name := bmHidden)
#eval SelfSupervised.BlockMAE.hiddenIndices
  (dataShape := [8]) bmBlocks 2 0
```
```leanOutput bmHidden (whitespace := lax)
#[0, 1, 4, 5]
```

These are the flattened positions that are zero in the first output. For training,
`SelfSupervised.BlockMAE.sample` pairs the masked batch with a row-major prefix of the original,
unmasked batch:

```lean (name := bmSample)
def bmBatchedSignal : Tensor Float [1, 8] :=
  [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]

#eval
  match SelfSupervised.BlockMAE.sample [1]
      (dataShape := [8]) 8
      bmBlocks 2 0 bmBatchedSignal with
  | .error message => s!"rejected: {message}"
  | .ok sample =>
      s!"{reprStr sample.input} / {reprStr sample.target}"
```
```leanOutput bmSample (whitespace := lax)
"[[0.000000, 0.000000, 3.000000, 4.000000, 0.000000,
 0.000000, 7.000000, 8.000000]] /
 [[1.000000, 2.000000, 3.000000, 4.000000, 5.000000,
 6.000000, 7.000000, 8.000000]]"
```

The input is masked and the target is not. The reconstruction width appears in the target shape,
and a prefix longer than the data is reported as a construction error rather than truncated. Which
reconstructed coordinates contribute to the loss is a separate part of the objective.
`hiddenIndices` returns the flattened coordinates that the same mask selects:
`SelfSupervised.BlockMAE.apply_scalar_at_unlinearize` states that, at every flattened position,
`apply` returns zero if the position is listed and the input value otherwise. A weighted loss can
therefore exclude the visible coordinates without restating the mask convention.

For the first mask, reconstruction errors at positions zero, one, four and five concern hidden
readings, and errors at positions two, three, six and seven concern readings the model already
sees. Summing over both groups gives a different objective from summing over the hidden positions
only. In either case the target must be the unmasked signal: with the masked input as target, the
objective would reward reproducing the inserted zeros. Shape checking cannot catch that mistake,
because the masked and original tensors have the same dimensions.

Block masks are deterministic. In `BlockMask.apply` the policy and the tensor have the same rank by
construction, since the policy's length is `shape.rank`. A zero period or a zero block width hides
nothing, and the lower-level coordinate helpers treat a rank mismatch or an out-of-bounds
coordinate as visible rather than substituting another mask. Randomized masking should choose the
period and offset, or another explicit mask, from recorded generator state. The coordinate
theorems `SelfSupervised.BlockMask.hidden_scalar_eq_zero` (at an in-range hidden coordinate the
output is zero) and `SelfSupervised.BlockMask.visible_scalar_eq_input` (at an in-range visible
coordinate it is the input value) hold for every shape, tensor, policy, period and offset; the
outputs above are instances of them.

# Low-Rank Adapters

A low-rank adapter changes a parameterized projection without replacing its base weight
{Informal.citep lora2022}[]. The LoRA tensor functions are in `TorchLean.NN.LoRA`, under `LoRA`.
The base weight has the `[outputWidth, inputWidth]` layout of `nn.linear`, so the weight of the
adapted layer is passed unchanged, and each row of an input whose last axis has size `inputWidth`
is multiplied by it. All leading axes are preserved, so the same definition covers a vector, a
batch or several leading axes. As in PEFT, an adapter stores two factors

$$`
A:\operatorname{Tensor}\;\alpha\;[\mathrm{rank},\mathrm{inputWidth}],
\qquad
B:\operatorname{Tensor}\;\alpha\;[\mathrm{outputWidth},\mathrm{rank}],
`

and adds $`(BA)\cdot\mathrm{scale}` to the base weight. For a rank-one adapter the update is an
outer product:

```lean (name := bmLora)
/-- A base projection keeping two of three coordinates. -/
def bmBase : Tensor Float [2, 3] :=
  [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

def bmAdapter : LoRA.Parameters Float 3 1 2 :=
  { inputFactor := [[1.0, 0.0, 2.0]]
    outputFactor := [[1.0], [3.0]] }

#eval LoRA.weightUpdate bmAdapter (0.5 : Float)
```
```leanOutput bmLora (whitespace := lax)
[[0.500000, 0.000000, 1.000000],
 [1.500000, 0.000000, 3.000000]]
```

$`BA` is the outer product $`(1,3)^{\top}(1,0,2)`, and the update is half of it. Adding it to the
base weight gives the weight the adapted layer applies:

```lean (name := bmLoraWeight)
#eval LoRA.effectiveWeight bmBase bmAdapter
  (0.5 : Float)
```
```leanOutput bmLoraWeight (whitespace := lax)
[[1.500000, 0.000000, 1.000000],
 [1.500000, 1.000000, 3.000000]]
```

The third column of the base weight is zero, and in the effective weight it is $`(1,3)`: the
adapted layer reads a coordinate that the base layer ignored. Applied to two input rows:

```lean (name := bmLoraApply)
def bmRows : Tensor Float [2, 3] :=
  [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]

#eval LoRA.linear (batchShape := [2])
  bmRows bmBase bmAdapter (0.5 : Float)
```
```leanOutput bmLoraApply (whitespace := lax)
[[2.500000, 5.500000], [1.500000, 1.500000]]
```

The base layer alone, `Tensor.linear` with the same weight and a zero bias, gives:

```lean (name := bmBaseApply)
#eval Tensor.linear bmRows bmBase (Tensor.full [2] 0.0)
```
```leanOutput bmBaseApply (whitespace := lax)
[[1.000000, 1.000000], [1.000000, 0.000000]]
```

Both rows change. The adapter adds $`\tfrac12(x_1+2x_3)\,(1,3)` to the output of an input
$`x`, so it changes every output whose input has $`x_1+2x_3\neq0`. The first input row sums the
columns of the effective weight, giving `(2.5, 5.5)`; the second selects its first column, giving
`(1.5, 1.5)`.
The call spells out `(batchShape := [2])` because the input type is
`Tensor α (batchShape ++ [inputWidth])`, and Lean does not solve for `batchShape` from the literal
shape `[2, 3]`.

We supplied both factors by hand here, so the outputs show the effect of the adapter independently
of any training procedure. The rank restricts the factorization of the weight update. Keeping
`scale` explicit allows the usual $`\alpha/\mathrm{rank}` choice as well as scheduled or other
scales.

These are pure tensor definitions, not a LoRA workflow integrated with the trainer. They do not
insert an adapter into an `nn.Sequential`, initialize its factors, freeze the base weight, or
restrict an optimizer to $`A` and $`B`. A training experiment has to build those choices into its
parameter pack and its forward and loss program.

# Objectives

The architecture determines the output tensor, not its interpretation. A `[classes]` output can be
used as logits for cross entropy, as scores for a margin loss or as input to a custom objective.
The objective is therefore part of the trainer configuration:

```
Trainer.create model { objective := .mse }
Trainer.create model { objective := .crossEntropy 0 }
Trainer.create model { objective := .custom "my loss" lossProgram }
```

Mean-squared error is the default objective. Cross entropy takes class weights of the output's
shape, such as one-hot rows, and the zero-based class axis: `[batch, classes]` uses axis `1`, and
`[batch, time, vocabulary]` uses axis `2`. A custom objective supplies a checked scalar loss program
and a name, and a saved run's settings record the name in place of the program. The loss is thus
visible in the training configuration rather than built into the model.

Training pairs the model with data and a loss and instantiates the mutable state it needs. Graph
lowering consumes the same immutable definition, with its shapes and parameter order.

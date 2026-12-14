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
import TorchLean.NN.Models.DeepONet
import TorchLean.NN.Builder.EncoderDecoder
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
import TorchLean.Tensor.Layers.Attention
import TorchLean.NN.Models.Recurrent.Stack
import TorchLean.NN.Attention.CausalMask
import TorchLean.NN.StateSpace.Causality
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device nn.ResNet.Shortcut nn.ViT.Pooling
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the main architecture families, their constructors, and their proved properties. -/

#doc (Manual) "Modern Models" =>
%%%
tag := "modern-models"
%%%

This page covers the architecture families that most of modern deep learning is built from:
batched multilayer perceptrons, residual networks, vision Transformers, recurrent networks, causal
Transformers, selective state-space models and Fourier neural operators. For each one we give the
mathematical definition, the configuration and constructor that implement it, the tensor shapes the
configuration determines, and the theorems we have about it. Those theorems are the
shape-preservation result for same padding, exact zeros under a causal mask, permutation
equivariance of self-attention, agreement of the online and two-pass softmax over the reals, and
prefix causality of state-space recurrences.

Shapes are computed by evaluating the configuration in Lean, without running the model. The PyTorch
transcripts next to them record the shapes and values of the corresponding PyTorch operations
{Informal.citep pytorch2019}[].

The reusable constructors live under {srcDir "TorchLean/NN/Models"}[`TorchLean/NN/Models`] and the
runnable applications under {srcDir "TorchLeanExamples/Models"}[`TorchLeanExamples/Models`]. A
constructor such as `nn.resnet` is rank-polymorphic, while the `resnet` command fixes a compact
CIFAR configuration so that the complete data and training path is a short local run.

Each architecture has its own module, and a file imports only the ones it uses. For the causal
Transformer that's a single module, whose imports bring in the layers the model is built from:

```
import TorchLean.NN.Models.CausalTransformer.LanguageModel
```

# Batching and Parameter Sharing

A one-hidden-layer network computes

$$`f_\theta(x)=W_2\,\rho(W_1x+b_1)+b_2.`

For a batch of $`B` vectors the shapes are

$$`X\in\mathbb{R}^{B\times d_{\mathrm{in}}},\qquad
W_1\in\mathbb{R}^{d_h\times d_{\mathrm{in}}},\qquad
W_2\in\mathbb{R}^{d_{\mathrm{out}}\times d_h}.`

TorchLean separates the per-sample model from the batch axis. Below, the per-sample model maps
`[3]` to `[2]`, and `nn.mapLeading` applies it at every index of a new leading axis with one shared
parameter set. A batch of eight needs eight sets of activations but only one set of parameters:
fifteen weights and five biases in the first affine map, ten weights and two biases in the second,
thirty-two scalars in all. The state shapes account for them directly:

```lean (name := mmBatchedShapes)
-- One parameter set, applied to all eight input rows.
def mmPerSample : nn.Builder (nn.Sequential [3] [2]) :=
  nn.Sequential![
    nn.linear 3 5,
    nn.op .relu,
    nn.linear 5 2
  ]

def mmBatched :
    nn.Builder (nn.Sequential [8, 3] [8, 2]) := do
  pure (nn.mapLeading [8] (← mmPerSample))

#eval nn.Sequential.stateShapes (nn.build 1 mmBatched)
```
```leanOutput mmBatchedShapes
[[5, 3], [5], [2, 5], [2]]
```

These are exactly the per-sample parameter shapes: the batch axis adds no parameters. On eight
identical input rows the batched model returns eight identical output rows. The model consists of
affine maps and a ReLU, with no operation that couples batch members, so in evaluation mode equal
rows go through the same computation. The values come from the seeded initial model, before any
training.

```lean (name := mmBatchedRun)
-- Identical rows in evaluation mode.
#eval do
  let model := nn.build 1 mmBatched
  let m ← nn.Module.instantiate model
    { backend := .maintained cpu }
  m.eval
  let out ← m.forward (Tensor.full [8, 3] 1.0)
  IO.println s!"{out}"
```
```leanOutput mmBatchedRun (whitespace := lax)
[[0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924],
 [0.133376, 0.625924]]
```

PyTorch writes the same model without mentioning the batch axis, because `nn.Linear` maps over any
number of leading dimensions:

```
# Parameter shapes, then all output rows against the first.
mlp = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2))
print([tuple(p.shape) for p in mlp.parameters()])
out = mlp(torch.ones(8, 3))
print(tuple(out.shape), bool(torch.all(out == out[0])))
```

```
[(5, 3), (5,), (2, 5), (2,)]
(8, 2) True
```

Both versions share parameters across the batch. The difference is that `[8, 3]` appears in the
TorchLean model's type, so a theorem or an exported graph about this model states which batch shape
it covers. The type doesn't by itself prove that rows are computed independently
({ref "torchlean_vs_pytorch"}[TorchLean and PyTorch] shows a real batched-versus-sliced discrepancy
of that kind). The cost is that the batch axis has to be named, and `nn.mapLeading` is where it is
named.

# Residual Networks

A residual block computes

$$`y=F_\theta(x)+S_\theta(x),`

where $`S` is either the identity or a projection {Informal.citep resnet2016}[]. The addition is
defined only when the two branches produce the same shape, so `nn.addBranches` requires matching
shapes, and the block's parameter list is the concatenation of the two branch lists:

```lean (name := mmBranches)
-- Both branches map 32 features to 8.
def mmBranches : nn.Builder (nn.Sequential [32] [8]) := do
  let wide ← nn.Sequential![nn.linear 32 8, nn.op .relu]
  let shortcut ← nn.linear 32 8
  pure (nn.addBranches wide shortcut)

#eval nn.Sequential.stateShapes (nn.build 3 mmBranches)
```
```leanOutput mmBranches
[[8, 32], [8], [8, 32], [8]]
```

A shortcut of the wrong width is a type error, so the mismatched block is never constructed:

```lean +error -keep (name := mmClash)
-- The shortcut produces six coordinates instead of eight.
def mmClash : nn.Builder (nn.Sequential [32] [8]) := do
  let wide ← nn.Sequential![nn.linear 32 8, nn.op .relu]
  let shortcut ← nn.linear 32 6
  pure (nn.addBranches wide shortcut)
```
```leanOutput mmClash (whitespace := lax)
Application type mismatch: The argument
  shortcut
has type
  nn.Sequential ([] ++ [32]) ([] ++ [6])
but is expected to have type
  nn.Sequential [32] [8]
in the application
  @nn.addBranches [32] [8] wide shortcut
```

With the identity as the shortcut and a single ReLU as the branch, the block has no parameters. It
computes $`x+\rho(x)`, so a negative coordinate passes through unchanged and a positive one is
doubled:

```lean (name := mmResidual)
def mmRes : nn.Builder (nn.Sequential [2] [2]) := do
  pure (nn.residual (← nn.Sequential![nn.op .relu]))

#eval do
  let m ← nn.Module.instantiate (nn.build 0 mmRes)
    { backend := .maintained cpu }
  m.eval
  let out ← m.forward [-1.0, 2.0]
  IO.println s!"x + relu x = {out}"
```
```leanOutput mmResidual
x + relu x = [-1.000000, 4.000000]
```

```
x = torch.tensor([-1.0, 2.0])
print((x + torch.relu(x)).tolist())
```

```
[-1.0, 4.0]
```

The two examples use the two choices of $`S`. In `mmBranches` the input and output widths differ,
so the shortcut is a learned projection. `mmRes` uses the identity shortcut and adds a correction of
the same width. At the negative coordinate the ReLU branch contributes zero and the input value is
returned unchanged. A learned residual branch therefore only has to represent a correction to its
input, not the input itself.

## ResNet Configuration

In {src "TorchLean/NN/Models/ResNet.lean"}[`TorchLean.NN.Models.ResNet`] the configuration
is indexed by the number $`d` of spatial axes:

```
-- Each stage determines its own width and spatial geometry.
structure ResNet.Config (d : Nat) where
  inChannels : Nat
  spatial : Tensor Nat [d]
  stem : Conv.Config d
  stages : List (ResNet.StageConfig d) := []
  classCount : Nat
```

Grid extents are ordinary values such as `[32, 32]`, with no nonzero proof in the configuration;
model validation rejects a zero extent before execution. Each stage has `first` and `second`
convolutions and a `shortcut`. Its branch applies the first convolution, ReLU and the second
convolution, and the stage then adds the shortcut and applies ReLU, as in Section 3.2 of
{Informal.citet resnet2016}[]. TorchLean's model leaves out the batch normalization the paper puts
after every convolution, and its stem is one convolution and a ReLU with no max pooling. For any
leading shape $`L`, the model boundary is:

$$`\operatorname{input}
=L\mathbin{+\!+}(C_{\mathrm{in}},n_1,\ldots,n_d),`

$$`\operatorname{output}=L\mathbin{+\!+}(C_{\mathrm{class}}).`

Inside the model, stage $`i` has its own channel count $`C_i` and spatial grid. In the following
configuration the stem produces sixteen channels, and one residual stage doubles the channels while
halving both spatial extents:

```lean (name := mmResNetShapes)
/-- Downsample the branch and shortcut to the same shape. -/
abbrev mmDownsample : nn.ResNet.StageConfig 2 :=
  { first :=
      { outChannels := 32, kernel := ![3, 3]
        stride := ![2, 2], padLow := ![1, 1] }
    second :=
      { outChannels := 32, kernel := ![3, 3]
        padLow := ![1, 1] }
    shortcut := projection
      { outChannels := 32, kernel := ![1, 1]
        stride := ![2, 2] } }

/-- A stem, one downsampling stage, and ten class scores. -/
abbrev mmResNet : nn.ResNet.Config 2 :=
  { inChannels := 3
    spatial := [32, 32]
    stem :=
      { outChannels := 16, kernel := ![3, 3]
        padLow := ![1, 1] }
    stages := [mmDownsample]
    classCount := 10 }

#eval (mmResNet.inputShape [8],
  mmDownsample.outputShape [32, 32] [8],
  mmResNet.outputShape [8])
```
```leanOutput mmResNetShapes (whitespace := lax)
([8, 3, 32, 32], [8, 32, 16, 16], [8, 10])
```

An identity shortcut is valid only when the branch preserves the complete feature shape. The
downsampling stage changes both width and grid, so its shortcut is a projection convolution.
`validate` checks, before any parameters are allocated, that each branch and its shortcut produce
the same channels and spatial extents:

```lean (name := mmResNetValidation)
#eval mmResNet.validate
```
```leanOutput mmResNetValidation
Except.ok ()
```

For stages that preserve the grid, `Shape.Window.samePadding ![1, 1]` gives a unit-stride
$`3\times3` kernel with padding one. Same padding preserves the spatial grid for every input and
every radius:

```lean (name := mmSamePadding)
#check @Shape.Window.convOutputSpatial_samePadding
```
```leanOutput mmSamePadding (whitespace := lax)
@Shape.Window.convOutputSpatial_samePadding :
  ∀ {d : ℕ} (input : Tensor ℕ [d]) (radius : Fin d → ℕ),
    (Shape.Window.samePadding radius).convOutputSpatial input = input
```

The theorem is about spatial extents only; an identity shortcut also needs the channel counts to
agree. The PyTorch transcript below runs the stem, global pooling and the head on their own, which
shows that pooling removes the spatial axes and keeps the channel axis:

```
# Pool over spatial positions; the channels become the
# classifier input.
conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
images = torch.zeros(8, 3, 32, 32)
print(tuple(conv(images).shape))
pooled = F.adaptive_avg_pool2d(conv(images), 1).flatten(1)
print(tuple(pooled.shape), tuple(nn.Linear(16, 10)(pooled).shape))
```

```
(8, 16, 32, 32)
(8, 16) (8, 10)
```

TorchLean's ResNet constructor is a convolutional stem, the configured list of residual stages,
global average pooling over all $`d` spatial axes and a linear classifier. With an empty stage list
it pools the stem output, and validation still checks the stem geometry and a positive class count.
Nothing in the constructor is specific to images, to two spatial dimensions or to a single batch
axis.

The stem on its own produces sixteen pooled features, while the Lean model above produces
thirty-two after its residual stage. The classifier input width is that final channel count,
independent of the spatial grid.

## Residual Branch Shapes

In the CIFAR application,
{src "TorchLeanExamples/Models/Vision/ResNet.lean"}[`TorchLeanExamples/Models/Vision/ResNet.lean`],
`modelConfig` uses the same shape rules. Each stage's second convolution fixes the next stage's
input channels, the last stage fixes the classifier input width, and a stage that changes width
needs a projection shortcut. When branches are built by hand instead of from a configuration, the
type checker enforces the same agreement, as the `mmClash` error above shows.

# Vision Transformers

A vision Transformer turns a spatial field into a token sequence with a patch convolution and then
applies a Transformer encoder {Informal.citep vit2021}[]. For an input with spatial extent
$`n_1\times\cdots\times n_d`, patch kernel $`k`, stride $`s`, padding $`p` and unit dilation, each
output extent is

$$`n'_i
=\left\lfloor\frac{n_i+2p_i-k_i}{s_i}\right\rfloor+1.`

The formula assumes a positive stride and enough padded input for one complete kernel. Model
validation rejects patch geometry that violates this, so a negative extent never arises.

If the patch convolution emits $`D` channels, the patch grid becomes a token sequence:

$$`B\times D\times n'_1\times\cdots\times n'_d
\;\longrightarrow\;
B\times N\times D,\qquad
N=\prod_i n'_i.`

In {src "TorchLean/NN/Models/ViT.lean"}[`TorchLean.NN.Models.ViT`] this conversion is
`ViT.patchesToTokens`. It reshapes the patch grid and moves the channel axis to the end, so the
Transformer blocks receive the conventional `batch × sequence × embedding` layout. Every
intermediate shape is a derived field of the configuration. The following configuration takes
$`32\times32` inputs with $`4\times4` non-overlapping patches, sixty-four embedding channels, four
heads of width sixteen, two blocks and a learned class slot:

```lean (name := mmVitConfig)
-- Four heads of width sixteen give the 64-channel
-- embedding width.
abbrev mmVit : nn.ViT.Config 2 :=
  { inChannels := 3
    spatial := [32, 32]
    patchEmbedding :=
      { outChannels := 64
        kernel := ![4, 4]
        stride := ![4, 4]
        padLow := ![0, 0] }
    headCount := 4
    headWidth := 16
    feedForwardWidth := 128
    layerCount := 2
    pooling := cls
    classCount := 10 }

#eval (mmVit.toEncoderConfig.patchGrid.to Shape,
  mmVit.toEncoderConfig.patchCount,
  mmVit.toEncoderConfig.sequenceLength)
```
```leanOutput mmVitConfig
([8, 8], 64, 65)
```

Stride-four patches on a $`32\times32` image give an $`8\times8` grid and sixty-four tokens, and
the class slot makes the encoded sequence length sixty-five. For a batch of eight, the patch grid,
the token sequence and the encoder output have these shapes:

```lean (name := mmVitStages)
#eval (mmVit.toEncoderConfig.patchShape [8],
  mmVit.toEncoderConfig.patchTokenShape [8],
  mmVit.toEncoderConfig.outputShape [8])
```
```leanOutput mmVitStages (whitespace := lax)
([8, 64, 8, 8], [8, 64, 64], [8, 65, 64])
```

The classifier then maps the image batch to one row of ten logits per image:

```lean (name := mmVitEnds)
#eval (mmVit.inputShape [8], mmVit.outputShape [8])
```
```leanOutput mmVitEnds
([8, 3, 32, 32], [8, 10])
```

In `[8, 64, 64]` the two axes of length sixty-four are different: one indexes patches and the other
indexes features within a token. A transposition of these two axes would preserve the shape, so the
shape alone can't detect it. The neighboring shapes separate them: the class slot extends the
sequence axis to sixty-five, while the embedding width stays at sixty-four.

The corresponding PyTorch operations make the reshape and the axis permutation explicit:

```
# Flatten the patch grid, then move channels behind the
# sequence axis.
patch = nn.Conv2d(3, 64, kernel_size=4, stride=4)
grid = patch(torch.zeros(8, 3, 32, 32))
print(tuple(grid.shape))
tokens = grid.flatten(2).transpose(1, 2)
print(tuple(tokens.shape))
cls = torch.zeros(8, 1, 64)
print(tuple(torch.cat([cls, tokens], dim=1).shape))
```

```
(8, 64, 8, 8)
(8, 64, 64)
(8, 65, 64)
```

The shapes agree at every stage. `flatten(2).transpose(1, 2)` computes the token tensor at runtime,
whereas `mmVit.toEncoderConfig.patchTokenShape [8]` computes its shape from the configuration
alone (`toEncoderConfig` selects the encoder settings of the classifier configuration). Computing a
shape doesn't validate the configuration; the model constructor calls
`ViT.EncoderConfig.validate` separately to reject an unusable patch grid.

## Patch Coverage

The floor in the extent formula determines how many complete patches fit. Changing only the patch
size of the configuration above from $`4\times4` to $`5\times5` gives:

```lean (name := mmVitOdd)
abbrev mmVitOdd : nn.ViT.Config 2 :=
  { mmVit with
    patchEmbedding :=
      { outChannels := 64
        kernel := ![5, 5]
        stride := ![5, 5]
        padLow := ![0, 0] } }

#eval (mmVitOdd.toEncoderConfig.patchGrid.to Shape,
  mmVitOdd.toEncoderConfig.patchCount,
  mmVitOdd.toEncoderConfig.sequenceLength)
```
```leanOutput mmVitOdd
([6, 6], 36, 37)
```

That is six patches per axis, thirty-six tokens, and thirty-seven with the class slot. Six patches
of width five cover thirty of the thirty-two pixels, so the last two rows and the last two columns
of every image never enter the computation. PyTorch's convolution produces the same grid:

```
patch = nn.Conv2d(3, 64, kernel_size=5, stride=5)
print(tuple(patch(torch.zeros(8, 3, 32, 32)).shape))
```

```
(8, 64, 6, 6)
```

Both follow the standard convolution convention, and the configuration is well typed: the
Transformer receives exactly the tokens the patch convolution produces. The discarded border shows
up in the derived grid before any images are loaded. Whether discarding those pixels is acceptable
is a modeling decision. More depth can't recover them; a smaller stride covers more of the image at
the price of more tokens for attention.

TorchLean's ViT constructor accepts any number of encoder blocks, adds a learned positional table
before the stack, and pools either by mean over tokens or through a learned class slot. The CIFAR
application in {src "TorchLeanExamples/Models/Vision/ViT.lean"}[`Vision/ViT.lean`] uses a
$`4\times4` crop, $`2\times2` patches and two blocks, which keeps the run short with the same
constructor. The encoder blocks use scaled dot-product attention without a mask; the attention
formula and its properties are in the causal Transformer section below.

# Recurrent Networks

Recurrent networks carry an explicit state through the sequence. Write $`h_{t-1}` for the state
before input $`x_t` and $`h_t` for the updated state. A vanilla recurrent network computes

$$`h_t=\phi(W_xx_t+W_hh_{t-1}+b),\qquad
y_t=W_yh_t+b_y.`

An LSTM replaces the single update by input, forget, output, and candidate gates:

$$`\begin{aligned}
i_t&=\sigma(W_ix_t+U_ih_{t-1}+b_i),\\
f_t&=\sigma(W_fx_t+U_fh_{t-1}+b_f),\\
o_t&=\sigma(W_ox_t+U_oh_{t-1}+b_o),\\
\tilde c_t&=\tanh(W_cx_t+U_ch_{t-1}+b_c),\\
c_t&=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\\
h_t&=o_t\odot\tanh(c_t).
\end{aligned}`

In the cell update, $`f_t` scales the old cell state and $`i_t` scales the candidate
$`\tilde c_t`. The output gate $`o_t` controls how much of the transformed cell state appears in
$`h_t`. These elementwise products require each gate to have the same width as the state it acts
on.

Within a layer the hidden and cell states have a fixed width across time, and different layers can
have different widths. `nn.Recurrent.Config.hiddenWidths` lists the widths in execution order, and
the `rnn`, `gru` and `lstm` constructors append a linear head at every time step:

```lean (name := mmRecurrent)
/-- Three recurrent layers with independent widths. -/
abbrev mmRecurrent : nn.Recurrent.Config :=
  { sequenceLength := 8
    inputWidth := 2
    hiddenWidths := [5, 3, 4]
    outputWidth := 1 }

example : nn.Builder (nn.Sequential [8, 2] [8, 1]) :=
  nn.Recurrent.gru mmRecurrent

example :
    { mmRecurrent with
      sequenceLength := 0
      hiddenWidths := [] }.validate = .ok () := by decide
```

The feature widths are $`2\to5\to3\to4\to1` and the time axis has length eight throughout. With
`hiddenWidths := []` only the time-distributed linear head remains, and it accepts an empty
sequence because there is no recurrent core to unroll. Input and output widths must be positive,
and a nonempty stack also requires a positive sequence length and positive hidden widths.

With `batchShape := [b]` the same constructors build the layers over a leading batch, and each
time step is one operation over all `b` sequences: the cells `nn.Layer.rnnCell`, `lstmCell` and
`gruCell` take any leading shape, and the scan moves the time axis to the front once and back once.

These trainable constructors start every call from the zero state and return the projected
sequence, so no hidden state survives between calls. The recurrent models in `Recurrent` take an
initial state instead. `sequence`, `stacked`, `generator`, `languageModel`, `encoderDecoder` and
`decode` also return the final state. `classifier` returns only its head output, `bidirectional`
only the aligned output stream, and `residual` its last residual feature (which is not a recurrent
state). A `Recurrent.Stack` is a list of cells with matching widths: `.cons` adds a cell whose
output width is the next cell's input width, and `.nil` is the identity with no recurrent state.
`States` has one state per layer, indexed by that layer's width (an LSTM layer carries both a
hidden and a cell tensor).

For two RNN cells with widths $`2\to3\to1`, the states have widths three and one:

```lean (name := mmReferenceStates)
open Ops nn.Layer in
example
    (first : Pack (Ref (m := Id) (α := Float))
      (rnnCellShapes 2 3))
    (second : Pack (Ref (m := Id) (α := Float))
      (rnnCellShapes 3 1))
    (h₃ : Tensor Float [3]) (h₁ : Tensor Float [1]) :
    (Recurrent.Stack.cons (Recurrent.Cell.rnn first)
        (.cons (Recurrent.Cell.rnn second) .nil) :
      Recurrent.Stack Id Float
        (fun width => Tensor Float [width]) 2 1).States :=
  (h₃, (h₁, ()))
```

`Recurrent.stacked` runs such a stack from given states, applies a head at every time step, and
returns the projected sequence together with the final states. An empty stack has state `()`, and
an empty sequence returns the supplied states unchanged. Below, one RNN cell of width one, with
weight $`\tfrac12` on the input and on the hidden state and no bias, runs from the zero state over
the inputs $`1, 0` with the identity head. The outputs are $`\tanh(0.5)` and
$`\tanh(0.5\tanh(0.5))`:

```lean (name := mmReferenceRun)
#eval
  let layers :
      Recurrent.Stack Id Float
        (fun width => Tensor Float [width]) 1 1 :=
    .cons (.rnn (.cons ([[0.5, 0.5]] : Tensor Float [1, 2])
      (.cons ([0.0] : Tensor Float [1]) .nil))) .nil
  let result :
      Tensor Float [2, 1] × (Tensor Float [1] × Unit) :=
    Recurrent.stacked (m := Id) layers pure ([0.0], ())
      ([[1.0], [0.0]] : Tensor Float [2, 1])
  (result.1, result.2.1)
```
```leanOutput mmReferenceRun
([[0.462117], [0.227033]], [0.227033])
```

The final state equals the last hidden row, and passing it as the initial state of the next call
continues the sequence. `Recurrent.sequence`, `classifier`, `generator`, `bidirectional`,
`languageModel`, `encoderDecoder`, `decode` and `residual` are the other recurrent models, each
defined for any cell and any head. `encoderDecoder` and `decode` take an optional self-attention
over the decoder inputs, and `decode` feeds each output back as the next input; with
`Recurrent.greedyNext` that is greedy decoding.

Because the models that return their final state (`sequence`, `stacked`, `generator` and
`languageModel`) also take an initial state, they can be run in chunks: the state left by one chunk
is the initial state of the next, while starting from zero begins a new sequence. `bidirectional`
reads the whole sequence and `residual` returns a feature, so neither can be chunked this way. An
LSTM's state has two parts, the hidden state and the cell state, and both must be carried; the
hidden output alone doesn't determine the next update.

# Causal Transformers

A Transformer replaces the recurrent state by attention over all positions
{Informal.citep transformer2017}[]. For $`H` attention heads of width $`D_h` the model width is

$$`D=H D_h,`

and scaled dot-product attention with an additive mask $`M` is

$$`\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{D_h}}+M\right)V.`

FlashAttention evaluates the same softmax over blocks of keys, keeping a running maximum and
rescaling its partial sums whenever the maximum grows. We call that schedule
`Softmax.Schedule.online`. Over the reals it gives the two-pass result for every block partition,
mask and multiplier (`Tensor.scaledDotProductAttention_online_eq`), and
{src "TorchLean/Verify/RuntimeApprox/OnlineSoftmax.lean"}[`OnlineSoftmax.lean`] bounds its rounding
error in every IEEE format, with the scores as inputs: the rounding of $`QK^\top` isn't included.

## Causal Masks

A causal language model factors the joint distribution as

$$`p_\theta(x_0,\ldots,x_T)
=\prod_{t=0}^{T}p_\theta(x_t\mid x_0,\ldots,x_{t-1}),`

so attention row $`i` must assign exactly zero probability to every key $`j>i`. TorchLean's mask is
an ordinary boolean tensor, in which a `true` entry permits the corresponding query–key pair:

```lean (name := mmMask)
-- Row i permits keys 0 through i.
#eval Attention.causalMask 4
```
```leanOutput mmMask (whitespace := lax)
[[true, false, false, false],
 [true, true, false, false],
 [true, true, true, false],
 [true, true, true, true]]
```

Masked attention is an ordinary function of three matrices and a mask. The next example takes three
two-dimensional queries, used also as keys, and three values, and evaluates attention with and
without the causal mask:

```lean (name := mmAttention)
-- The same Q, K and V in both runs; only the mask differs.
def mmQ : Tensor Float [3, 2] :=
  [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
def mmV : Tensor Float [3, 2] :=
  [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

-- PyTorch's default scale 1/√2 for width two.
def mmScale : Float := 1 / Attention.scaleDenominator 2

#eval Tensor.scaledDotProductAttention (batch := [])
  mmQ mmQ mmV mmScale (some (Attention.causalMask 3))
#eval Tensor.scaledDotProductAttention (batch := [])
  mmQ mmQ mmV mmScale
```
```leanOutput mmAttention (whitespace := lax)
[[1.000000, 2.000000], [2.339523, 3.339523],
 [3.510470, 4.510470]]
```
```leanOutput mmAttention (whitespace := lax)
[[3.000000, 4.000000], [3.406673, 4.406673],
 [3.510470, 4.510470]]
```

The first masked row is exactly the first value row, because position zero attends only to itself.
The two runs agree on the last row, because the last query sees every key in both. PyTorch gives
the same values on the same inputs in double precision:

```
q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
v = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
print(F.scaled_dot_product_attention(q, q, v, is_causal=True).tolist())
print(F.scaled_dot_product_attention(q, q, v).tolist())
```

```
[[1.0, 2.0], [2.3395230986533138, 3.3395230986533138],
 [3.5104695304536615, 4.510469530453662]]
[[3.0, 4.0], [3.4066725560787154, 4.406672556078716],
 [3.5104695304536615, 4.510469530453662]]
```

Rounded to six decimal places, the PyTorch values are the Lean values.

The inputs are chosen so that the outputs can be checked by hand. Every value row has second
coordinate one greater than its first, and attention outputs are convex combinations of value rows,
so every output row has the same difference. In the causal run the middle output lies between the
first two value rows, its only permitted keys, while the unmasked middle row also puts weight on
the third value, which gives it a larger first coordinate. Both computations use the scale factor
$`1/\sqrt{D_h}`. Every causal row here has a visible key, so the examples don't exercise the
convention that a fully blocked row returns zeros.

Causality means that extending the sequence doesn't change the outputs already produced. Appending
a fourth token to the same three leaves the first three rows unchanged:

```lean (name := mmPrefix)
-- The first three rows of Q and V are those of mmQ and mmV.
def mmQ4 : Tensor Float [4, 2] :=
  [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 2.0]]
def mmV4 : Tensor Float [4, 2] :=
  [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]

#eval Tensor.scaledDotProductAttention (batch := [])
  mmQ4 mmQ4 mmV4 mmScale (some (Attention.causalMask 4))
```
```leanOutput mmPrefix (whitespace := lax)
[[1.000000, 2.000000], [2.339523, 3.339523],
 [3.510470, 4.510470], [5.837654, 6.837654]]
```

The fourth row uses all four values, and the first three agree with the shorter run. This checks
prefix preservation on these inputs only. The exact zeros behind it hold for every score matrix,
by the theorem in the section on exact masking below.

## Permutation Symmetry

Attention has a symmetry that is the reason the GPT and ViT constructors add a positional table
before their stacks. Permuting the keys and values by the same permutation, with the queries fixed,
leaves every unmasked attention row unchanged, because the row is a sum over key positions and real
addition is invariant under permutation. In floating point the last bits can change, since the
summation order changes. Reversing the three keys and values:

```lean (name := mmPermute)
-- Keys and their values reversed together; queries fixed.
def mmKRev : Tensor Float [3, 2] :=
  [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
def mmVRev : Tensor Float [3, 2] :=
  [[5.0, 6.0], [3.0, 4.0], [1.0, 2.0]]

#eval Tensor.scaledDotProductAttention (batch := [])
  mmQ mmKRev mmVRev mmScale
#eval Tensor.scaledDotProductAttention (batch := [])
  mmQ mmKRev mmVRev mmScale (some (Attention.causalMask 3))
```
```leanOutput mmPermute (whitespace := lax)
[[3.000000, 4.000000], [3.406673, 4.406673],
 [3.510470, 4.510470]]
```
```leanOutput mmPermute (whitespace := lax)
[[5.000000, 6.000000], [4.000000, 5.000000],
 [3.510470, 4.510470]]
```

The unmasked output agrees with the earlier unmasked result to the six decimals shown. For each
query, permuting keys and values together permutes the attention scores and the values they weight
by the same permutation, which leaves the weighted sum unchanged over the reals.

Permuting the input of self-attention is a different operation, because it permutes the queries as
well. Without a mask or positional information the output rows are then permuted in the same way.
This is permutation equivariance, which `selfAttention_reindexOuter` in
{src "TorchLean/NN/Attention/PermutationEquivariance.lean"}[
`PermutationEquivariance.lean`] proves for the real-valued specification. In the GPT and ViT
constructors, learned positional tables give identical tokens at different positions different
inputs {Informal.citep transformer2017}[]{Informal.citep vit2021}[].

The masked output changes, because the causal mask is tied to array positions while the keys and
values move. The first query still sees only slot zero, which after the reversal holds the value
that was last in the original order. A causal mask makes visibility depend on position, and
positional embeddings make features depend on position; either one breaks the symmetry.

The double-precision PyTorch output shows the effect of the summation order in the last digits:

```
q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
k = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
v = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
vp = torch.tensor([[5.0, 6.0], [3.0, 4.0], [1.0, 2.0]], dtype=torch.float64)
print(F.scaled_dot_product_attention(q, q, v).tolist())
print(F.scaled_dot_product_attention(q, k, vp).tolist())
print(F.scaled_dot_product_attention(q, k, vp, is_causal=True).tolist())
```

```
[[3.0, 4.0], [3.4066725560787154, 4.406672556078716],
 [3.5104695304536615, 4.510469530453662]]
[[3.0, 4.0], [3.4066725560787154, 4.406672556078715],
 [3.510469530453662, 4.510469530453662]]
[[5.0, 6.0], [4.0, 5.0],
 [3.510469530453662, 4.510469530453662]]
```

In the second row the last digit changes, from `4.406672556078716` before the permutation to
`4.406672556078715` after it. The symmetry is exact over $`\mathbb{R}` and approximate in
binary64, because reordering the terms reorders the rounding; the six decimals of the Lean output
hide the difference. {ref "floats"}[Floating-Point Semantics] discusses what such rounding
differences mean for claims about executable computations.

## Exact Masking and Finite Sentinels

A common implementation replaces blocked logits by a large negative constant before the softmax.
TorchLean instead sets the blocked softmax numerators to zero. The difference matters even though
a sufficiently negative binary64 input underflows:

```lean (name := mmSentinel)
-- One floating-point exponential, not a normalized masked
-- row.
#eval Float.exp (-1000.0)
```
```leanOutput mmSentinel
0.000000
```

This exponential underflows to zero, but that doesn't make a finite sentinel safe in general. The
stable softmax subtracts the row maximum, so a row in which every entry is the sentinel becomes a
row of zeros before exponentiation and produces uniform weights instead of an all-zero masked row.

The causality theorem of the specification layer is stated over $`\mathbb{R}`, where the
exponential of every real number is strictly positive. With a finite sentinel the strict-future
weights would be positive (with a size depending on the sentinel and the other logits), and no
exact-zero theorem could hold. Because the blocked numerators are zero by definition, the theorem
is an exact equality:

```lean (name := mmCausalThm)
open Softmax in
#check @innermost_causalMask_eq_zero
```
```leanOutput mmCausalThm (whitespace := lax)
@innermost_causalMask_eq_zero :
  ∀ {nQ nK diagonal : ℕ} (scores : Tensor ℝ [nQ, nK]) (i : Fin nQ) (j : Fin nK),
    ↑i + diagonal < ↑j →
      (innermost scores (some (Attention.causalMask nQ nK diagonal))).get2 i j = 0
```

For every score matrix, every diagonal offset and every query–key pair with
$`i+\mathit{diagonal}<j`, the attention weight is exactly zero. The examples above evaluate the
same specification at `Float`. {ref "runtime-approximation"}[Runtime Approximation] develops error
bounds for rounded operations, but those bounds have their own hypotheses and don't by themselves
make the `Float` execution of attention equivalent to its real-valued specification.

The theorem is about attention alone. In the examples the queries, keys and values were written by
hand, while in a language model they are computed by earlier layers. If a query at the current
position were computed from a future token, zeroing the strict-future attention weights wouldn't
remove that information. The causal-mask theorem is therefore one part of a model-level argument,
whose other parts must show that embeddings, projections, normalization and any state updates
depend only on the prefix.

## GPT-Family Constructor

In
{src "TorchLean/NN/Models/CausalTransformer.lean"}[`TorchLean.NN.Models.CausalTransformer`],
the shared constructor has the architecture

```
token embedding
  -> learned positional embedding
  -> masked Transformer blocks
  -> layer normalization
  -> vocabulary projection
```

The configuration records sequence length, vocabulary size, head count, head width, feed-forward
width, depth, activation, dropout, normalization order and initialization. The constructor takes
the leading shape of a particular run as a separate argument, so the batch size isn't part of the
architecture. "GPT-2-style" refers to the architecture only: the `gpt2` and `chargpt` commands
train it from scratch and don't load OpenAI's GPT-2 weights. {ref "model-examples-deep-dive"}[Case
Studies] counts the parameters of a small CharGPT configuration and runs it on Tiny Shakespeare.

## Cached Decoding

Generating text one token at a time with the full forward pass recomputes the keys and values of
every earlier position at every step. The key-value cache of
{src "TorchLean/NN/Layer/Attention/Cache.lean"}[`Layer/Attention/Cache.lean`] keeps them instead:
`MultiheadAttention.step` projects only the new rows, rotates them at their positions when the
layer uses RoPE, appends them to the cache and attends under the mask
`causalMask new (past + new) past`. The cache holds the key-value heads only, so grouped-query
attention caches fewer heads than it queries. `Transformer.EncoderLayer.step` and
`Transformer.Decoder.step` decode every stack of `TorchLean.Transformer`, decoder-only and
encoder-decoder, with all the options of their forward passes, and
{src "TorchLean/NN/Models/CausalTransformer/Decode.lean"}[`CausalTransformer/Decode.lean`] reads
the trained parameter list of any `nn.CausalTransformer` model into those records:
`Decoder.decode` runs a prompt and then one position at a time, and `Decoder.generate` decodes
greedily.

The cached rows are the rows of the full computation.
`Attention.scaledDotProductAttention_step`, at every scalar type, states that the attention of the
new query rows over the cached keys and values, under `causalMask new (past + new) past`, equals
rows `past + j` of the causal attention of the whole sequence, and
`Attention.scaledDotProductAttention_causal_prefix` that the causal attention of a prefix is the
prefix of the causal attention. The test `TorchLeanTest.Models.Decode` compares every decoded
logit with the model's forward pass on the whole sequence.

# Encoder-Decoder Transformers

An encoder-decoder model reads two sequences, so as a trainable `nn.Sequential`, which reads one
tensor, its input is the joint stream `batchShape ++ [sourceLength + targetLength, width]`, the
source rows first. `nn.transformerDecoderLayer` is one decoder layer over that stream: it reads
the source rows as the memory, rewrites the target rows with the causal self-attention, the
cross-attention to the memory and the feed-forward network, and passes the memory on unchanged,
so stacked layers (`nn.transformerDecoder`) all read the encoder's output. `nn.encoderDecoder`
joins any source embedding, encoder, target embedding, decoder and head. The decoder layer reads
the encoder layer's configuration, so one record gives both halves: the original Transformer's
post-norm ReLU layers, T5's pre-norm RMSNorm layers without biases, or RMSNorm with SwiGLU, RoPE
and grouped-query attention. A copy task over one-hot rows:

```lean (name := mmEncoderDecoder)
example : nn.Builder
    (nn.Sequential [4, 6 + 6, 10] [4, 6, 10]) := do
  let config : nn.TransformerEncoderLayer.Config :=
    { headCount := 2, headWidth := 8
      feedForwardWidth := 32, activation := .relu }
  let sourceEmbedding ←
    nn.linear 10 16 (batchShape := [4, 6])
  let encoder ←
    nn.transformerEncoder
      { layerCount := 1, layer := config }
      (sequenceLength := 6) (modelWidth := 16)
      (batchShape := [4])
  let targetEmbedding ←
    nn.linear 10 16 (batchShape := [4, 6])
  let decoder ←
    nn.transformerDecoder
      { layerCount := 1, layer := config }
      (sourceLength := 6) (targetLength := 6)
      (modelWidth := 16) (batchShape := [4])
  let head ← nn.linear 16 10 (batchShape := [4, 6])
  pure (nn.encoderDecoder [4] sourceEmbedding encoder
    targetEmbedding decoder head)
```

For next-token training the target rows are the target shifted right by one position, a start
token first. `TorchLeanTest.Models.EncoderDecoder` trains the three configurations above on a
copy task through `Trainer.create` and checks that a decoder layer returns its memory rows
unchanged.

# State-Space Models

Selective state-space models such as Mamba have an explicit state like recurrent networks, but
their scan parameters depend on the input {Informal.citep mamba2024}[]. With the same convention as
for recurrent networks, where the readout uses the updated state, a simplified state-space
recurrence is

$$`h_t=A_t h_{t-1}+B_t x_t,\qquad
y_t=C_t h_t+D_t x_t.`

{src "TorchLean/NN/Models/Mamba.lean"}[`TorchLean.NN.Models.Mamba`] holds the trainable side
of this:

- `Mamba.Config`, which records the vocabulary size and an ordered list of `modelWidths`, together
  with the expansion, state width, and convolution kernel width used by its layers.
- `Mamba.languageModel`, a model of token ids (`nn.IndexedModel`): an embedding table of the first
  layer's width, a stack of trainable selective state-space layers and a linear projection back to
  vocabulary logits at every time step. Its layers use operations covered by TorchLean's autograd
  tape, and LibTorch provides CUDA execution; on CUDA the embedding reads the ids as indices.

Validation is a function of the configuration and the sequence length. Called before model
construction, it rejects invalid extents before any model tensors are allocated:

```lean (name := mmMambaConfig)
abbrev mmMamba : nn.Mamba.Config :=
  { vocabularySize := 256, modelWidths := [32, 16] }

#eval mmMamba.validate 0
#eval mmMamba.validate 8
#eval (mmMamba.tokenShape 8, mmMamba.outputShape 8)
```
```leanOutput mmMambaConfig
Except.error "Mamba: sequence length must be positive"
```
```leanOutput mmMambaConfig
Except.ok ()
```
```leanOutput mmMambaConfig
([8], [8, 256])
```

`[0, 256]` is a valid tensor shape, but a nonempty Mamba stack requires a positive sequence length,
and `validate` reports the violation before a scan runs. The shape calculation in the last line is
independent of validation.

An empty `modelWidths` list builds only an embedding of the vocabulary's width and the
vocabulary-to-vocabulary linear head. That model accepts a zero-length sequence, and its validation
ignores the unused scan settings. The vocabulary size must be positive, and nonempty layers also
require positive model widths:

```lean (name := mmMambaHead)
example :
    ({ vocabularySize := 256, modelWidths := []
       expansion := 0, stateWidth := 0, kernelWidth := 0 }
      : nn.Mamba.Config).validate 0 = .ok () := by
  decide
```

The input is one token id per position and the output one row of logits over the same vocabulary
per position, so next-token training shifts the token ids by one position and scores the logits
against them as labels (`target := .labels (mmMamba.tokenShape 8) [] 256`). The hidden widths,
thirty-two and then sixteen, are independent of the external width 256, which the embedding maps
from and the vocabulary projection restores after the recurrent layers.

In the trainable core, $`\Delta`, $`B_t` and $`C_t` are computed from the current token features.
The recurrence is `Mamba.run` in
{src "TorchLean/NN/Models/Mamba/Recurrence.lean"}[`TorchLean.NN.Models.Mamba.Recurrence`], written
once over the operation interface. The constructor runs it on trainable parameters. Under the pure
interpreter `Ops Id α` it is a function of tensors with explicit state and convolution history, and
the properties of the recurrence are stated about that function.

The recurrent counterpart of the attention causality theorem is stated for these runs in
{src "TorchLean/NN/StateSpace/Causality.lean"}[`Causality.lean`]: for any initial state $`h_0` and
any sequences $`xs` and $`ys`,

$$`\operatorname{take}\,|xs|\;\bigl(\operatorname{run}(h_0,\;xs\mathbin{+\!+}ys)\bigr)
=\operatorname{run}(h_0,\;xs).`

That is, appending future tokens doesn't change the outputs already emitted for a prefix. The file
proves this once for the projected diagonal run `Dynamics.DiagonalSSM.projectedRun`
(`projectedRun_causal`), whose ungated and gated cases are the runs of an S4 layer and of the
compact Mamba block, and once for the selective recurrence `Mamba.run` (`Mamba.run_causal`) from
any recurrent state and causal-convolution history. Both proofs rest on the scan algebra in
{src "TorchLean/NN/StateSpace/Scan.lean"}[`Scan.lean`]. The theorems are stated for these runs
because a runtime may compute the selective scan in chunks or in parallel, and such a runtime has
to refine them.

TorchLean's trainable constructor uses a selective Mamba-1 block with input-dependent state
parameters and an explicit convolution history. Its time-step projection is stored as a dense
matrix. A checkpoint with low-rank factors would have to be multiplied out to match this
parameterization, and training the dense matrix then updates a different set of independent
parameters. The example below uses the smaller `Mamba.DiagonalBlock` instead, whose arithmetic is
easy to check by hand.

## Mamba Scan Example

The block has one input channel, two state channels, one output channel, a zero gate projection
and no skip term:

```lean (name := mmScanDefs)
-- Opposite decay signs keep the two state channels apart
-- in the output.
def mmSsm : Dynamics.DiagonalSSM Float 2 :=
  { A := [0.5, -0.5], B := [1.0, 1.0]
    C := [1.0, 2.0], D := [0.0, 0.0] }

def mmBlock : Mamba.DiagonalBlock Float 1 2 1 :=
  { inProj := [[1.0], [1.0]]
    gateProj := [[0.0], [0.0]]
    outProj := [[1.0, 1.0]]
    ssm := mmSsm }

def mmH0 : Tensor Float [2] := [0.0, 0.0]
def mmXs : Array (Tensor Float [1]) :=
  #[[1.0], [0.0], [1.0]]

def mmOut (xs : Array (Tensor Float [1])) :
    Array (Tensor Float [1]) :=
  let (_, ys) := mmBlock.ssm.projectedRun mmBlock.inProj
    mmBlock.outProj (some mmBlock.gate) mmH0 xs
  ys

#eval mmOut mmXs
```
```leanOutput mmScanDefs
#[[1.500000], [-0.250000], [1.875000]]
```

`projectedRun` returns the final state and the outputs, and `mmOut` keeps the outputs.

With a zero gate projection the gate is $`\sigma(0)=\tfrac12` at every step, so each readout is
halved. For the first token the input projects to $`(1,1)`, the state becomes
$`A\odot 0+B\odot(1,1)=(1,1)`, the readout is $`C\odot(1,1)=(1,2)`, halving gives $`(0.5,1)`, and
the output projection sums the two channels to $`1.5`. The zero token then decays the state to
$`(0.5,-0.5)`, with readout $`(0.5,-1)` and output $`-0.25`. The third token brings the state to
$`(1.25,1.25)` and the output to $`1.875`.

After two more tokens, the prefix of the longer run can be compared with the original outputs:

```lean (name := mmScanCausal)
def mmYs : Array (Tensor Float [1]) :=
  #[[2.0], [-1.0]]

#eval mmOut (mmXs ++ mmYs)
#eval
  (mmOut (mmXs ++ mmYs)).take mmXs.size == mmOut mmXs
```
```leanOutput mmScanCausal (whitespace := lax)
#[[1.500000], [-0.250000], [1.875000], [2.687500], [-1.531250]]
```
```leanOutput mmScanCausal
true
```

The first three entries of the longer run are the original outputs, and the Boolean comparison
checks the equality beyond the printed digits. That is one block on one pair of sequences. The
theorem covers every block, every initial state and every pair of sequences, and instantiating it
at these definitions proves the same equality:

```lean (name := mmScanProof)
-- The general theorem at these Float parameters and inputs.
-- The block's run is the projected run of its core, gated
-- by its gate.
open Dynamics.DiagonalSSM in
example :
    (mmOut (mmXs ++ mmYs)).take mmXs.size = mmOut mmXs :=
  projectedRun_causal mmBlock.ssm mmBlock.inProj
    mmBlock.outProj (some mmBlock.gate) mmH0 mmXs mmYs
```

The proof is the theorem applied to these arguments, with no calculation specific to these five
tokens.

On the trainable path, TorchLean's autograd operations run on CPU or CUDA, and the CUDA selective
scan is an ATen composition with a backward rule of our own. None of this proves the CUDA
implementation equivalent to the Mamba specification. {ref "gpu-and-cuda"}[GPU Execution]
describes the runtime boundary.

# Neural Operators

A Fourier neural operator (FNO) learns a map between functions sampled on a grid, instead of a map
between fixed feature vectors {Informal.citep fno2021}[]. One spectral block has the form

$$`v_{\ell+1}(x)
=\sigma\!\left(W_\ell v_\ell(x)
+\mathcal F^{-1}\!\left(R_\ell\cdot\mathcal F(v_\ell)\right)(x)\right).`

The first term is local: $`W_\ell` mixes channels at each grid point. The spectral term is global:
it transforms the whole field, multiplies the retained Fourier coefficients by learned weights
$`R_\ell`, and transforms back. The activation $`\sigma` acts on the sum. The set of retained modes
therefore determines which frequencies the spectral branch can change.

In {src "TorchLean/NN/Models/FNO.lean"}[`TorchLean.NN.Models.FNO`] the configuration is
parameterized by the spatial rank, like the ResNet and ViT configurations. With a grid of
sixty-four points, a mode-band width of twelve, a latent width of thirty-two and four blocks, the
model maps a sampled field to a sampled field on the same grid:

```lean (name := mmFnoShapes)
-- A scalar field on 64 points, with a leading batch axis.
abbrev mmFno : nn.FNO.Config 1 :=
  { spatial := [64]
    modes := [12]
    width := 32
    layerCount := 4 }

#eval (mmFno.inputShape [8], mmFno.outputShape [8])
```
```leanOutput mmFnoShapes
([8, 64], [8, 64])
```

The defaults describe scalar fields. With `inputFeatures` and `outputFeatures` each grid point can
carry a vector or a tensor instead, for example three input quantities and a two-by-two output
tensor at each point, on the same spatial grid:

```lean (name := mmFnoFeatures)
abbrev mmTensorFno : nn.FNO.Config 1 :=
  { mmFno with
    inputFeatures := [3]
    outputFeatures := [2, 2] }

#eval (mmTensorFno.inputShape [8],
  mmTensorFno.outputShape [8])
```
```leanOutput mmFnoFeatures
([8, 64, 3], [8, 64, 2, 2])
```

The lift maps the input features to the latent channels and the projection maps the latent channels
to the output features; the Fourier transforms act only on the spatial axes. Feature shapes must
have a positive number of entries (`[]` means one scalar per point, not zero entries), while an
empty batch is allowed.

On each full-DFT axis, `modes` is the width of each of two index bands, so a width of four on a
sixteen-point axis retains eight indices. In the second example the two bands on an eight-point
axis overlap:

```lean (name := mmModes)
-- Disjoint bands, then overlapping bands.
open FNO (isRetainedCoordinate) in
#eval ((List.range 16).filter (isRetainedCoordinate 16 4),
  (List.range 8).filter (isRetainedCoordinate 8 6))
```
```leanOutput mmModes (whitespace := lax)
([0, 1, 2, 3, 12, 13, 14, 15],
 [0, 1, 2, 3, 4, 5, 6, 7])
```

On an axis of length 16, indices $`0,\ldots,3` are the zero and the low positive frequencies, and
indices $`12,\ldots,15` are the frequencies $`-4,\ldots,-1`. The two bands are not symmetric
pairs: the mask includes $`-4` but excludes $`+4`. When the bands overlap, the whole axis is
retained, with no index counted twice. PyTorch uses the same FFT index convention:

```
# Storage indices as signed frequencies, then the two bands.
freqs = (torch.fft.fftfreq(16) * 16).to(torch.int64)
print(freqs.tolist())
print([i for i in range(16) if abs(int(freqs[i])) < 4 or int(freqs[i]) == -4])
```

```
[0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1]
[0, 1, 2, 3, 12, 13, 14, 15]
```

The constructor transforms each spatial axis separately. With `spectralPath := .automatic`, eager
CUDA execution uses LibTorch FFTs and the other interpreters evaluate the per-axis rules
`Tensor.rfft` and `Tensor.irfft`. With `spectralPath := .denseReference` each axis is multiplied
by the dense DFT matrices of `nn.functional.rfft` and `nn.functional.irfft`, with the same weights
and checkpoint layout. Both paths compute the same full-spectrum model. On the CPU they give the
same values; on CUDA, cuFFT and the dense products round differently.

The field shape $`[8,64]` says that there are eight independent sampled fields with sixty-four
spatial values each. It says nothing about the hidden channel width, the retained Fourier bands or
the physical spacing of the samples, which are part of the model and data configuration, so two
operators with this boundary can learn different maps. Comparing their predictions requires the
same grid and coordinate convention as well as the same tensor extents, since a shifted field has
the right number of entries but represents a different function.

The `fno1d_burgers` command uses this constructor on a one-dimensional grid, with the same model
and weight layout on CPU and CUDA; the selected runtime determines how the transforms execute. The
Burgers case study in {ref "model-examples-deep-dive"}[Case Studies] follows that computation in
detail.

## DeepONet

A DeepONet {Informal.citep deeponet2021}[] learns an operator $`G` from samples
$`(u, y, G(u)(y))`: a branch network maps the values of $`u` at fixed sensors to features
$`b_k(u)`, a trunk network maps the query point $`y` to features $`t_k(y)`, and the prediction is

$$`G(u)(y)\approx\sum_{k<p}b_k(u)\,t_k(y)+b_0.`

`nn.deepONet branch trunk` takes the two networks as any models and reads rows of the sensor
values followed by the query point; the inner products of all rows are one batched matrix product,
and with `outputs` channels each channel has its own block of branch features and its own bias.
For the antiderivative operator with 100 sensors:

```lean (name := mmDeepONet)
example : nn.Builder
    (nn.Sequential [64, 100 + 1] [64, 1]) := do
  let branch ← nn.mlp 100 40 { hiddenWidths := [40] }
    (batchShape := [64])
  let trunk ← nn.Sequential![
    nn.mlp 1 40 { hiddenWidths := [40] }
      (batchShape := [64]),
    nn.op .relu]
  pure (nn.deepONet branch trunk)
```

# References

The architectures are {Informal.citet resnet2016}[], {Informal.citet transformer2017}[],
{Informal.citet vit2021}[], {Informal.citet mamba2024}[], and {Informal.citet fno2021}[]. We
compare shapes and numbers against {Informal.citet pytorch2019}[] throughout.

- PyTorch pages for the operations used in the transcripts:
  [`nn.Conv2d`](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html),
  [`torch.fft`](https://pytorch.org/docs/stable/fft.html), and the entry for
  `scaled_dot_product_attention` on the
  [`torch.nn.functional`](https://pytorch.org/docs/stable/nn.functional.html) page.
- TorchLean sources shown above:
  {src "TorchLean/NN/Builder/Blocks.lean"}[`Blocks`],
  {src "TorchLean/Tensor/Layers/Attention.lean"}[`Attention`],
  {src "TorchLean/NN/Attention/CausalMask.lean"}[`CausalMask`], and
  {src "TorchLean/NN/Models/FNO/Block.lean"}[`Fno`].

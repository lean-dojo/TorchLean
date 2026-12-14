import VersoManual
import TorchLeanExamples.Models.Vision.ResNet
import TorchLeanExamples.Models.Vision.ViT
import TorchLeanExamples.Models.Operators.FNOBurgers
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Data.Image
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.PPO
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.UNet
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Activation.Kind
open Shape (size)
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: three end-to-end case studies, CharGPT, ResNet and ViT on CIFAR, and an FNO. -/

#doc (Manual) "Case Studies" =>
%%%
tag := "model-examples-deep-dive"
file := "Case-Studies"
%%%

This page works through three complete applications: CharGPT, a character-level causal Transformer
trained on Tiny Shakespeare; residual and vision-Transformer classifiers on CIFAR-10; and a Fourier
neural operator for the viscous Burgers equation. Each one comes with the commands that prepare the
data and run training, the parameter layout derived from the model definition, and the part of the
computation that matters most for that model: causal masking for CharGPT, residual joins and patch
tokens for the classifiers, and spectral truncation for the neural operator.

Two kinds of results appear. The Lean evaluations derive shapes and parameter counts from the model
definitions, and hold for every model built from those definitions. The commands produce
checkpoints, logs and predictions, which describe one run. A parameter count can expose a missing
bias, a different width or accidental weight sharing, but it can't establish that two forward
computations are equal.

# A Baseline for Cross-Entropy Loss

CharGPT and the two CIFAR classifiers are trained with cross entropy, and the first loss of such a
run is easier to read against a baseline. For a classifier over $`V` categories, cross entropy is
the negative logarithm of the probability assigned to the target class. A uniform prediction
assigns every class probability $`1/V`, giving the loss

$$`-\log\frac1V=\log V`

for every label. It describes a uniform predictor, not a randomly initialized model:

```lean (name := dpLnV)
-- The uniform-prediction loss for three class counts.
#eval show IO Unit from do
  for classes in [10, 65, 1000] do
    let value := Float.log (Nat.toFloat classes)
    IO.println s!"ln {classes} = {value}"
```
```leanOutput dpLnV
ln 10 = 2.302585
ln 65 = 4.174387
ln 1000 = 6.907755
```

Equal logits give the uniform distribution, so in PyTorch the same values come from zero logits:

```
# With equal logits the target label doesn't matter.
import torch
import torch.nn.functional as F
F.cross_entropy(torch.zeros(1, 10), torch.tensor([3])).item()
F.cross_entropy(torch.zeros(1, 65), torch.tensor([21])).item()
```

The two calls compute $`\log 10` and $`\log 65` in binary32, which agree with 2.302585 and
4.174387 to the digits printed by Lean. A nonuniform initial prediction can give a higher or lower
loss on any one label, and the average also depends on the label distribution, so a deviation from
$`\log V` alone doesn't indicate a configuration error.

Because cross entropy averages log probabilities, confident mistakes weigh heavily: two models
that assign the correct class the same mean probability can have different mean losses if one of
them makes a few very confident mistakes. The baseline needs no checkpoint, which is what makes it
useful as a scale for the first reported losses. The distribution of the predictions is a separate
question.

# CharGPT

CharGPT is a character-level causal Transformer. Its vocabulary is the set of distinct characters
in the training corpus, and a run writes the trained parameters, a validation trace and generated
text.

Prepare the corpus:

```terminal
python3 scripts/datasets/download_example_data.py --tiny-shakespeare
```

Then run the two-update smoke configuration:

```terminal
scripts/lake.sh -R -K cuda=true exe torchlean chargpt --device cuda \
  --tiny-shakespeare --preset smoke \
  --save-checkpoint /tmp/chargpt.state \
  --log /tmp/chargpt-trainlog.json
```

The smoke preset performs two optimizer updates and writes a checkpoint and a training log.
Validation uses a disjoint ten-percent suffix of the corpus. With 65 distinct characters its cross
entropy can be compared with $`\log 65`, although a loss close to that baseline doesn't mean that
the predicted distributions are uniform.

At the character level the tokenization is simple: each distinct character is a category, and
training predicts the next category at every position of a short window, with no separate subword
tokenizer. During generation, sampled characters become later inputs. The validation trace measures
prediction on held-out windows, while the generated continuation shows the model continuing from
its own samples. Two updates exercise all of these paths but say nothing about the quality of the
language model.

## CharGPT Architecture

Let $`B` be the batch size, $`T` the window length, $`V` the vocabulary size and $`D` the model
width. A batch of token windows $`I\in\mathbb{N}^{B\times T}` contains ids smaller than $`V`, and
the indexed API carries this bound in the type of each id. Looking up the token embedding table
$`E` gives

$$`E[I]\in\mathbb{R}^{B\times T\times D}.`

The model adds a learned positional table to these embeddings and applies pre-normalized
Transformer blocks, two in the smoke preset. For a block input $`X`, attention mixes the visible
positions and the feed-forward branch acts on each position independently. Each branch normalizes
its input and adds its result back to the residual stream:

$$`\begin{aligned}
Z_1&=X+\operatorname{Dropout}
  \left(\operatorname{MHA}(\operatorname{LN}(X))\right),\\
Z_2&=Z_1+\operatorname{Dropout}
  \left(W_2\,\rho(W_1\operatorname{LN}(Z_1)+b_1)+b_2\right).
\end{aligned}`

A final layer normalization and a linear projection produce the logits

$$`\operatorname{logits}\in\mathbb{R}^{B\times T\times V}.`

Here $`\rho` is ReLU, following the lecture architecture, while the shared `Config` defaults to
GELU; the configuration below sets `activation := relu`.

The training target is the same token window shifted by one position, so cross entropy at position
$`t` uses the character $`x_{t+1}`. The reusable GPT API can tie the output projection to the
embedding table, but CharGPT uses an independent output head, which has its own 2,080 weights in
the table below.

The shared architecture is defined in
{srcDir "TorchLean/NN/Models/CausalTransformer"}[TorchLean/NN/Models/CausalTransformer/].
CharGPT's corpus split, configuration presets, evaluation loop, generation and checkpoint handling
are in {src "TorchLeanExamples/Models/Sequence/CharGPT.lean"}[
TorchLeanExamples/Models/Sequence/CharGPT.lean].

In the smoke preset with a batch of two windows, the input has shape `[2, 16]` and the logits have
shape `[2, 16, 65]`: thirty-two target predictions per batch, each with sixty-five scores. Because
the target is the shifted input, causality is essential. If a query could read the following token
of the input window, it could read the very character it is trained to predict. The causal mask
excludes this while keeping the parallel training computation over all thirty-two targets.

## Parameter Layout

The smoke preset has 30,017 parameters, in the embeddings, two Transformer blocks, the final
normalization and the output head. Its dimensions are fixed by this configuration:

```lean (name := dpSmokeCfg)
def dpSmoke : nn.CausalTransformer.Config :=
  { sequenceLength := 16, vocabularySize := 65
    headCount := 4, headWidth := 8
    feedForwardWidth := 128, layerCount := 2
    activation := relu
    parameterInit? := some (.normal 0.0 0.02) }
```

The model width isn't a field. It is `headCount * headWidth`, here four heads of width eight give
a width of 32, so a width that the heads don't divide can't be written down at all.

We build the indexed model from this configuration for a batch of two windows:

```lean (name := dpGptDef)
-- Tokens are bounded vocabulary indices; each window gives
-- one row of logits per position.
def dpGpt : nn.IndexedModel (dpSmoke.tokenShape [2])
    (dpSmoke.vocabularyShape [2])
    (Fin dpSmoke.vocabularySize) :=
  nn.build 0 <|
    nn.CausalTransformer.indexed dpSmoke [2]
```

The parameters are stored in the order token embedding, positional embedding, thirteen tensors per
Transformer block, final layer normalization and vocabulary head, so each group is a contiguous
range of the state:

```lean (name := dpCountDef)
/-- Scalars in a contiguous run of parameter shapes. -/
def dpRun (shapes : List Shape) (start len : Nat) : Nat :=
  ((shapes.drop start).take len).foldl
    (fun total s => total + Shape.size s) 0
```

```lean (name := dpCount)
#eval show IO Unit from do
  let shapes := dpGpt.stateShapes
  IO.println s!"tensors  = {shapes.length}"
  IO.println s!"token    = {dpRun shapes 0 1}"
  IO.println s!"position = {dpRun shapes 1 1}"
  IO.println s!"block 1  = {dpRun shapes 2 13}"
  IO.println s!"block 2  = {dpRun shapes 15 13}"
  IO.println s!"final ln = {dpRun shapes 28 2}"
  IO.println s!"head     = {dpRun shapes 30 2}"
  IO.println s!"total    = {dpRun shapes 0 shapes.length}"
```
```leanOutput dpCount
tensors  = 32
token    = 2080
position = 512
block 1  = 12608
block 2  = 12608
final ln = 64
head     = 2145
total    = 30017
```

Group by group, the parameters expand as follows:

:::table +header
*
  * Part
  * Shapes
  * Scalars
*
  * token embedding
  * `[65, 32]`
  * 2,080
*
  * positional embedding
  * `[16, 32]`
  * 512
*
  * one block, layer norms
  * 4 tensors `[32]`
  * 128
*
  * one block, attention
  * 4 tensors `[32, 32]` plus one `[32]`
  * 4,128
*
  * one block, feed forward
  * `[128, 32]`, `[128]`, `[32, 128]`, `[32]`
  * 8,352
*
  * final layer norm
  * 2 tensors `[32]`
  * 64
*
  * vocabulary head
  * `[65, 32]`, `[65]`
  * 2,145
:::

Two blocks of 12,608 plus 2,080, 512, 64 and 2,145 give 30,017. In attention, the query, key,
value and output projections are each a square width-by-width matrix, and only the output
projection has a bias, which gives 4,128 scalars instead of 4,224. This is TorchLean's
parameterization of the architecture of {Informal.citet transformer2017}[], and the count says
nothing about compatibility with GPT-2 checkpoints.

The same groups describe the corresponding PyTorch modules {Informal.citep pytorch2019}[]:

```
# A sketch of the corresponding modules.
tok = nn.Embedding(65, 32);  pos = nn.Embedding(16, 32)
block: LayerNorm(32); Linear(32,32,bias=False) x 3;
       Linear(32,32); LayerNorm(32);
       Linear(32,128); Linear(128,32)
lnf = nn.LayerNorm(32);  head = nn.Linear(32, 65)

```

The embedding table and the vocabulary head both have shape `[65, 32]` but separate storage; tying
them would remove one of the two and change the count. The batch size doesn't appear anywhere in
the layout, since a larger batch adds activations, not parameters.

## Parameter Counts and Dropout State

Given the layout, the parameter count is a closed form in five integers:

```lean (name := dpFormulaDef)
/-- Trainable scalars in a GPT with this shape. -/
def dpParameters
    (vocab context width feedForward layers : Nat) : Nat :=
  let perBlock :=
    4 * width * width + 2 * width * feedForward +
      6 * width + feedForward
  vocab * width + context * width + layers * perBlock +
    2 * width + width * vocab + vocab
```

```lean (name := dpFormula)
-- No model is allocated for either count.
#eval show IO Unit from do
  IO.println s!"smoke    = {dpParameters 65 16 32 128 2}"
  IO.println s!"karpathy = {dpParameters 65 256 384 1536 6}"
```
```leanOutput dpFormula
smoke    = 30017
karpathy = 10788929
```

The closed form agrees with the built smoke model. For the lecture configuration described below it
gives 10,788,929 trainable scalars, about 359 times as many.

A model's stored state can include tensors that no optimizer updates, running statistics for
example. Dropout adds none {Informal.citep dropout2014}[]: its probability is a configuration value,
checked by `validateConfig`, so with dropout enabled the stored state is still exactly the
parameters:

```lean (name := dpDropDef)
def dpDrop : nn.CausalTransformer.Config :=
  { dpSmoke with dropout? := some 0.2 }

def dpGptDrop : nn.IndexedModel (dpDrop.tokenShape [2])
    (dpDrop.vocabularyShape [2])
    (Fin dpDrop.vocabularySize) :=
  nn.build 0 <|
    nn.CausalTransformer.indexed dpDrop [2]
```

```lean (name := dpDropRun)
-- The trainable count excludes state marked non-trainable.
#eval show IO Unit from do
  let shapes := dpGptDrop.stateShapes
  let trainable := dpGptDrop.roles.trainableSize
  IO.println s!"tensors   = {shapes.length}"
  IO.println s!"stored    = {dpRun shapes 0 shapes.length}"
  IO.println s!"trainable = {trainable}"
```
```leanOutput dpDropRun
tensors   = 32
stored    = 30017
trainable = 30017
```

The dropout layers after attention and after the feed-forward network have no state, so a
checkpoint of the smoke model also fits the model with dropout. When stored and trainable state
differ, as in a model with running statistics, the command reports a separate
`non_trainable_state_scalars` count.

## Causal Attention

A causal mask blocks attention from query position $`i` to every future key position $`j`:

$$`j>i\quad\Longrightarrow\quad
\operatorname{attentionWeight}_{i,j}=0.`

With zero weight on every future position, the weighted sum can't depend on those values. In
PyTorch, filling the blocked scores with negative infinity gives these weights. For a row with one
allowed entry:

```
# The three future keys are blocked.
scores = torch.tensor([[0.5, 1.5, -0.5, 2.0]])
mask = torch.tensor([[False, True, True, True]])
torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
```

Position zero attends only to itself, so its attention row is exactly $`(1,0,0,0)`.

Under a mask, TorchLean's `Softmax.vec` sets each numerator to
`if allowed then exp (score - pivot) else 0`, where the pivot is the first largest allowed score,
and normalizes over the allowed entries. A large finite penalty instead leaves a positive weight on
each blocked position. On the same row:

```lean (name := dpMask)
-- Boolean exclusion and a finite score penalty.
def maskScores : Tensor Float [4] :=
  [0.5, 1.5, -0.5, 2.0]

def maskAllow : Tensor Bool [4] :=
  [true, false, false, false]

def maskedRow : Tensor Float [4] :=
  Softmax.vec maskScores (some maskAllow)

-- A large finite penalty instead of a mask.
def biasedScores : Tensor Float [4] :=
  [0.5, 1.5 - 30.0, -0.5 - 30.0, 2.0 - 30.0]

def biasedRow : Tensor Float [4] :=
  Tensor.softmax biasedScores ⟨0, Nat.one_pos⟩

#eval maskedRow
#eval biasedRow
#eval maskedRow.getScalar 3 == 0.0
#eval biasedRow.getScalar 3 == 0.0
#eval Float.log (biasedRow.getScalar 3)
```

```leanOutput dpMask
[1.000000, 0.000000, 0.000000, 0.000000]
```
```leanOutput dpMask
[1.000000, 0.000000, 0.000000, 0.000000]
```
```leanOutput dpMask
true
```
```leanOutput dpMask
false
```
```leanOutput dpMask
-28.500000
```

The two rows print identically at six decimals, but the equality tests distinguish them. The masked
entry is exactly `0.0`, while the penalized entry is about $`e^{-28.5}\approx4.19\times10^{-13}`,
as its logarithm shows. A test that compared the printed rows would miss the difference.

A larger finite penalty makes the leak smaller, and a large enough one underflows. A hard mask sets
the blocked weights to zero by definition, and this also matters for the backward pass.
`Softmax.backwardFromWeights` computes
`dScores = weights ⊙ (dWeights - Σⱼ dWeightsⱼ * weightsⱼ)`, so when the remaining arithmetic is
finite, a zero forward weight gives zero gradient into that logit. A small positive weight can
carry a nonzero gradient, whose size also depends on the upstream cotangent and the weighted sum.

The row has a single visible key so that the expected answer doesn't depend on its score. With
several allowed keys the score differences still matter: the mask restricts the support, not the
distribution within it.

## Changing Width, Heads and Context

Every structural parameter of the smoke preset can be overridden:

```terminal
# Width stays divisible by the head count.
scripts/lake.sh -R -K cuda=true exe torchlean chargpt --device cuda \
  --tiny-shakespeare --preset smoke \
  --width 64 --heads 4 --layers 3 --seq-len 64 \
  --batch-size 8 --steps 20 --eval-every 5 --eval-iters 4
```

`--heads` must divide `--width` so that the width splits into equal heads. The parser rejects this
request before it tokenizes the corpus or allocates parameters:

```terminal
# Four heads don't divide a width of 30.
scripts/lake.sh -R -K cuda=true exe torchlean chargpt --device cuda \
  --tiny-shakespeare --preset smoke --width 30 --heads 4
```

Attention compares every query with every key in each head, so with $`H` heads of width $`D_h` the
attention work grows quadratically in the window length $`T`:

$$`\operatorname{cost}_{\mathrm{attention}}
=O(BHT^2D_h).`

A larger width enlarges the projection and feed-forward matrix products, while a longer context
also enlarges the score matrices and the autograd state saved for them, a cost that the parameter
count doesn't show. From the smoke to the lecture settings the parameter count grows by a factor of
about 359, while each head's score matrix grows by a factor of $`(256/16)^2=256`.

`--data-file PATH` points the corpus loader at any UTF-8 text file, and the vocabulary is then the
character set of that file.

The `karpathy` preset uses batch 64, context 256, width 384, six heads, six blocks, dropout 0.2
and 5,000 AdamW updates {Informal.citep adamw2019}[]. Training its 10,788,929 parameters takes
substantially more work than the smoke run:

```terminal
scripts/lake.sh -R -K cuda=true exe torchlean chargpt --device cuda \
  --tiny-shakespeare --preset karpathy
```

The architecture and hyperparameters follow [Karpathy's lecture
model](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py), while the runtime and the
implementation are TorchLean's. Nothing guarantees bit-for-bit agreement with the Python program,
and the command doesn't load pretrained GPT-2 weights.

# ResNet and ViT on CIFAR

The second case study trains two ten-class CIFAR-10 classifiers, a residual network
{Informal.citep resnet2016}[] and a vision Transformer {Informal.citep vit2021}[], on the same
prepared arrays with the same trainer, optimizer, loss and runtime options. Only the architecture
differs. {ref "modern-models"}[Modern Models] covers the constructors and their shape rules in
general; this section looks at the two concrete applications.

```terminal
# The same prepared arrays for both runs.
python3 scripts/datasets/download_example_data.py --cifar10

scripts/lake.sh exe torchlean resnet --device cpu --n-total 1 --steps 1 \
  --log /tmp/resnet-trainlog.json

scripts/lake.sh exe torchlean vit --device cpu --n-total 1 --steps 1 \
  --log /tmp/vit-trainlog.json
```

Both applications use batches of one image, so `--n-total 1` supplies one batch. A larger
`--n-total` supplies more one-image batches, while `--steps` sets the number of optimizer updates.
The log records the run's losses and configuration.

## Residual Geometry

The {src "TorchLeanExamples/Models/Vision/ResNet.lean"}[`ResNet application`] crops each image to
$`3\times8\times8`, lifts it to four hidden channels, applies two shape-preserving residual blocks,
averages over the spatial axes and emits ten logits:

```lean (name := dpResnet)
-- The application's crop shape and parameter state.
open TorchLeanExamples.Models.Vision.ResNet in
#eval show IO Unit from do
  let shapes :=
    nn.Sequential.stateShapes (nn.build 0 (model 1))
  let input := modelConfig.inputShape [1]
  let output := modelConfig.outputShape [1]
  IO.println s!"{input} -> {output}"
  IO.println s!"tensors = {shapes.length}"
  IO.println s!"scalars = {dpRun shapes 0 shapes.length}"
  IO.println s!"shapes  = {shapes.take 3}"
```
```leanOutput dpResnet (whitespace := lax)
[1, 3, 8, 8] -> [1, 10]
tensors = 12
scalars = 754
shapes  = [[4, 3, 3, 3], [4], [4, 4, 3, 3]]
```

The twelve tensors are a `3 -> 4` stem convolution with bias, four `4 -> 4` convolutions with bias
(two in each residual block) and the `[10, 4]` classifier with its bias. By module:

```
stem  Conv2d(3, 4, 3, padding=1)   -> 112
mid   Conv2d(4, 4, 3, padding=1) x 4 -> 592
head  Linear(4, 10)                -> 50
total = 112 + 592 + 50 = 754
```

At every residual join, both branches have shape

$$`1\times4\times8\times8.`

Equal branch shapes allow the elementwise addition with identity shortcuts. Model construction
enforces this, but it doesn't check the labels, the numerical conditioning, or whether an unproved
runtime kernel conforms to its specification. Global averaging reduces the residual output to four
channel features, so each feature pools its responses over all spatial positions before the
classifier.

## Patch Geometry

The {src "TorchLeanExamples/Models/Vision/ViT.lean"}[`ViT application`] uses a convolution to create
patch embeddings, reshapes the patch grid into a token sequence and applies two Transformer encoder
blocks. If the patch grid is $`H'\times W'`, the token count is

$$`N=H'W'.`

The example crops to $`4\times4` and uses $`2\times2` patches with stride two, so $`H'=W'=2` and
$`N=4`. It prepends a class token and classifies from that token's output, so the learned
positional table has five rows, one per patch and one for the class token:

```lean (name := dpVit)
-- The patch projection, class token and positional table.
open TorchLeanExamples.Models.Vision.ViT in
#eval show IO Unit from do
  let shapes :=
    nn.Sequential.stateShapes (nn.build 0 (model 1))
  let input := modelConfig.inputShape [1]
  let output := modelConfig.outputShape [1]
  IO.println s!"{input} -> {output}"
  IO.println s!"tensors  = {shapes.length}"
  IO.println s!"scalars  = {dpRun shapes 0 shapes.length}"
  IO.println s!"patch    = {shapes.take 2}"
  IO.println s!"cls, pos = {(shapes.drop 2).take 2}"
```
```leanOutput dpVit (whitespace := lax)
[1, 3, 4, 4] -> [1, 10]
tensors  = 34
scalars  = 454
patch    = [[4, 3, 2, 2], [4]]
cls, pos = [[1, 4], [5, 4]]
```

In PyTorch, the corresponding patch projection is:

```
conv = nn.Conv2d(3, 4, kernel_size=2, stride=2)
conv(torch.zeros(1, 3, 4, 4)).shape
```

It produces a two-by-two grid of width-four vectors, which the conversion

$$`B\times D\times H'\times W'
\longrightarrow B\times N\times D`

flattens into four patch tokens; the class token takes the fifth positional row. In the ViT model
this conversion is a layer of its own. In this
application the patch count and the feature width are both four, so a transposed axis order would
go unnoticed by the shapes. {ref "modern-models"}[Modern Models] discusses the same ambiguity for
the larger ViT configuration.

## Initial Cross-Entropy Loss

A ten-class model's initial loss depends on the probability it assigns to each selected label, so
a value above or below $`\log 10=2.302585` alone doesn't indicate a bug. Averaging over more
examples gives a broader measurement, although a nonuniform head need not have expected loss
$`\log 10`. With eight samples and ten updates:

```terminal
# Dataset rows and update count are set independently.
scripts/lake.sh exe torchlean resnet --device cpu --n-total 8 --steps 10
scripts/lake.sh exe torchlean vit --device cpu --n-total 8 --steps 10
```

Cross entropy measures the probability assigned to the target. A ten-class loss of 4.6 means a low
target probability (about $`e^{-4.6}\approx0.01`), not that the head behaves like a hundred-class
model. The logits, labels and selected examples are what to inspect before looking for a cause.

## Model Comparison

The crop size, the parameter count and the computation all differ between the two applications, so
their losses don't compare the architectures; that would need a common data and evaluation
protocol. What the runs do expose is the objects each model builds:

- model summaries and parameter shapes, as printed above
- the residual join (where both branches must have identical shape) against the spatial-to-token
  conversion (where the axis order must be right)
- the backend capsules printed by adding `--show-backend`
- the JSON metadata written by `--log`.

Each capsule printed by `--show-backend` records its provider and the evidence attached to its
shape, value and derivative claims. The portable CPU profile selects reference operations, and CUDA
numerical operations use LibTorch. A capsule describes the selected implementation and its
contract, while the loss measures the model on the chosen examples.

# Burgers Neural Operator

The third case study learns the solution operator of the viscous Burgers equation
$`\partial_t u+u\,\partial_xu=\nu\,\partial_{xx}u` on $`[0,1]` with a Fourier neural operator
{Informal.citep fno2021}[]. From the values of the initial field at 32 grid points the model
predicts the values at a later time, $`u_0(x_i)\mapsto u_T(x_i)` for $`i=0,\ldots,31`. Each row
of the dataset is a whole field, not a single spatial point, so the model can relate distant
positions.

Prepare the dataset:

```terminal
# Paired initial and terminal fields on a 32-point grid.
python3 TorchLeanExamples/Data/prepare_fno1d_burgers.py \
  --download --grid 32 --ntrain 128 --ntest 32
```

A one-update CUDA run over four training fields and two held-out fields, which saves the held-out
predictions:

```terminal
scripts/lake.sh -R -K cuda=true exe torchlean fno1d_burgers --device cuda \
  --steps 1 --lr 0.003 \
  --train-rows 4 --test-rows 2 --eval-rows 2 \
  --log /tmp/fno-trainlog.json \
  --plot-csv /tmp/fno-predictions.csv
```

The predictions can be plotted against their targets with:

```terminal
python3 TorchLeanExamples/Data/plot_fno1d_burgers.py \
  --csv /tmp/fno-predictions.csv
```

The reported train and test MSEs are measured on different fields. The prediction CSV shows
whether the error is concentrated near a steep feature or spread across the grid, which an averaged
loss hides.

## Spectral Layer

Let $`v\in\mathbb R^{N\times C}` be a field with $`C` latent channels. The spectral branch computes
a discrete Fourier transform, keeps a configured set of frequencies, multiplies those modes by
learned complex weights and transforms back:

$$`\begin{aligned}
\widehat v_k &= \sum_{j=0}^{N-1}v_j e^{-2\pi i jk/N},\\
\widehat y_k &= R_{\theta,k}\widehat v_k \quad\text{for retained }k,\\
y &= \mathcal F^{-1}(\widehat y).
\end{aligned}`

A pointwise linear branch is added before the activation. The command uses grid $`N=32`, width
$`8`, a mode budget of eight and one spectral residual block.

Each retained Fourier coefficient describes a pattern over the whole periodic grid, so changing one
learned channel map changes the output at many spatial positions after the inverse transform. The
pointwise branch supplies the local channel transformation next to this global one. The mode budget
restricts the frequencies the spectral branch can act on, and leaves the input and output shapes
unchanged.

## Portable Model Architecture

On CPU, the command runs the full-spectrum parameterization through the generic trainer:

```terminal
scripts/lake.sh exe torchlean fno1d_burgers --device cpu \
  --steps 1 --train-rows 4 --test-rows 2 --eval-rows 2
```

A scalar field on 32 points gains a channel axis, is lifted to eight channels by a pointwise linear
map, passes through one FNO block, and is projected back to one channel and then to a bare field.
The reshapes around the pointwise maps are layers of their own, as in the ViT patch conversion. The
model's state shapes give its parameter count:

```lean (name := dpFno)
-- Real and imaginary spectral weights are stored for every
-- frequency, including the masked ones.
open TorchLeanExamples.Models.Operators.FNOBurgers in
#eval show IO Unit from do
  let shapes := nn.Sequential.stateShapes (nn.build 0 model)
  IO.println s!"scalars = {dpRun shapes 0 shapes.length}"
  IO.println s!"shapes  = {shapes}"
```
```leanOutput dpFno (whitespace := lax)
scalars = 4193
shapes  = [[8, 1], [8], [32, 8, 8], [32, 8, 8], [8, 8], [8],
  [1, 8], [1]]
```

The two `[32, 8, 8]` tensors are the real and imaginary parts of $`R_\theta`, one $`8\times8`
channel map for each of the 32 frequencies. Because real and imaginary parts are stored
separately, a complex multiplication is assembled from four real matrix products,

$$`(a+bi)(c+di)=(ac-bd)+(ad+bc)i,`

and the inverse transform recombines them, so the whole layer is expressed with real tensor
operations. With the default `spectralPath := .automatic` it transforms each spatial axis in turn:
CUDA execution uses LibTorch FFT operations, while CPU execution and typed graphs evaluate the
rules `Tensor.rfft` and `Tensor.irfft` along each axis. With `spectralPath := .denseReference` each
axis is instead multiplied by the dense DFT matrices of `nn.functional.rfft` and
`nn.functional.irfft`. Both choices use the same state shapes and learned weights.

For a grid with axis lengths $`n_1,\ldots,n_d`, the phase is

$$`-2\pi i\sum_{a=1}^{d}\frac{k_a x_a}{n_a}.`

A one-dimensional FFT of the flattened spatial index would compute a different transform.
TorchLean's per-axis implementation keeps the multidimensional phase, also when the axis lengths
differ or are odd, and its normalized inverse divides by $`\prod_a n_a`.

## Fourier Mode Bands

The mode budget is the width of a band at each end of the frequency axis, not the number of
retained frequencies. The layer's membership test is `FNO.isRetainedCoordinate`:

```lean (name := dpBand)
-- Half and full frequency coverage.
open FNO in
#eval show IO Unit from do
  let kept :=
    (List.range 32).filter (isRetainedCoordinate 32 8)
  IO.println s!"kept  = {kept}"
  IO.println s!"count = {kept.length} of 32"
  let wide :=
    (List.range 32).filter (isRetainedCoordinate 32 16)
  IO.println s!"modes=16 keeps {wide.length} of 32"
```
```leanOutput dpBand (whitespace := lax)
kept  = [0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30,
  31]
count = 16 of 32
modes=16 keeps 32 of 32
```

The two bands retain sixteen of the thirty-two bins. FFT arrays store the negative frequencies in
the second half:

```
# Array positions as signed Fourier frequencies.
import numpy as np
(np.fft.fftfreq(32) * 32).astype(int)[:10]
(np.fft.fftfreq(32) * 32).astype(int)[-10:]
```

Bins 24 through 31 are the frequencies $`-8` through $`-1`, so the retained set is exactly the
frequencies with $`|k|\le 8` except $`+8`. A real input has a conjugate-symmetric spectrum, but
the retained set keeps $`-8` without $`+8`, and the learned complex weights at $`k` and $`-k` are
independent. The portable layer takes the real part of its inverse transform; the two bands by
themselves don't make the spectral output conjugate-symmetric.

At `modes=16` the bands meet and retain the whole axis. Each frequency has its own learned channel
map, and distinct frequency bins aren't mixed. The {src "TorchLean/NN/Models/FNO.lean"}[FNO
configuration] uses the same rule when the requested bands overlap.

## Spectral Storage and Transform Cost

After the learned channel map, the portable layer masks the transformed field, so the discarded
frequency slices receive zero data-loss gradient whenever the intermediate arithmetic is finite.
For grid 32 and eight modes, sixteen slices are discarded, each with real and imaginary
$`8\times8` weights, so

$$`16\times8\times8\times2=2048`

of the portable path's 4,193 stored numbers have zero data-loss gradient on finite inputs. An
optimizer with weight decay or existing momentum can still change them, so a zero loss gradient
doesn't make them constant.

The full-spectrum construction gives a uniform representation for any number of spatial axes at
the cost of these unused weight slices, and CPU and GPU share it, with the same checkpoint layout.
For $`N=\prod_a n_a` spatial points both paths transform one axis at a time. With dense per-axis
products, as on the dense reference path and in the CPU rules, the transforms take
$`O(N\sum_a n_a)` work per channel, or $`O(N\sum_a\log n_a)` with native FFTs. These costs are for
the transforms only, not for the learned channel maps or the whole training step.

Of the 4,193 stored scalars, the two spectral tensors account for 4,096, and the other ninety-seven
belong to the lift, the pointwise branch and the projection. A representation that stores only the
retained bins could therefore shrink the checkpoint without changing the external `[32] → [32]`
contract.

## One Model Across Devices

On CPU and GPU the Burgers application uses the same
{src "TorchLean/NN/Models/FNO.lean"}[`FNO constructor`] and the shared trainer, with no
FNO-specific CUDA training loop. Grid dimensions,
retained frequency bands, activation, initialization and parameter layout don't depend on the
device, and TorchLean owns the tape, the optimizer and the explicit gradient rules on both.
Floating-point reduction order and rounding can still differ between the two devices, so
numerical comparisons need tolerances and aligned optimizer state, and speed comparisons need
matched workloads measured on the target device.

# Application Coverage

Each application exercises different structure, depends on different external inputs and produces
different artifacts:

:::table +header
*
  * Application
  * Structure exercised
  * External inputs
  * Main artifacts
*
  * CharGPT
  * causal windows, heads, depth, token IDs
  * LibTorch execution and corpus file
  * checkpoint, validation log, generated text
*
  * ResNet / ViT
  * residual joins or patch-token layout
  * CIFAR arrays and selected runtime
  * classification loss log
*
  * FNO
  * field shape, retained Fourier modes
  * dataset preparation and LibTorch FFT operations
  * train/test loss and prediction CSV
:::

For the {ref "generative-models"}[generative models] the schedule and the sampler also determine
what happens after training, and in {ref "reinforcement-learning"}[reinforcement learning] the
environment and the recorded rollouts determine what the learner observes. In neither case does a
model configuration alone describe the complete experiment.

The checkpoint and dataset files produced by these commands are runtime artifacts, not proof
objects. Loading one checks its declared schema and dimensions where the command implements those
checks. It doesn't establish provenance, reproduce the optimizer history, or prove that two files
with the same shape encode the same model or dataset.

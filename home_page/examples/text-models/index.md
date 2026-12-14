---
title: Text Models Walkthrough
---

This walkthrough trains two sequence models on text with TorchLean: a small GPT-style causal
Transformer and a selective state-space model in the style of Mamba. Both are language models over
byte tokens (the GPT command can also use GPT-2 BPE), trained for next-token prediction with the
same trainer, automatic differentiation and loss logs. The GPT example also saves a checkpoint,
reloads it, and generates text from a prompt.

Given a token sequence $t_1, \ldots, t_{n+1}$, a causal language model produces logits $z_k$ at
each position $k \le n$ that may depend only on $t_1, \ldots, t_k$. Training minimizes the
cross-entropy of the next token,

$$
  \mathcal{L} = -\frac{1}{n} \sum_{k=1}^{n} \log \operatorname{softmax}(z_k)_{t_{k+1}},
$$

averaged over the positions (and over the batch, when there is one). The two models differ in how
$z_k$ depends on the prefix: attention over positions $1, \ldots, k$ in the Transformer, a
recurrent state in Mamba.

Run the shell commands from the repository root. The CUDA examples need a compatible LibTorch SDK
and GPU, so follow the [installation guide]({{ '/installation/#nvidia-cuda' | relative_url }})
first. On an AMD GPU, swap `-Kcuda=true` for `-Krocm=true` and use a ROCm build of torch
([AMD ROCm]({{ '/installation/#amd-rocm' | relative_url }})). The commands keep `--device cuda`
there too, since ROCm's torch shows the GPU as a `cuda` device. On AMD the run uses ROCm's
cross-entropy kernel, and on an MI355X it returned zero for a loss that TorchLean computes as the
least positive subnormal, so a training loss can differ in that tail.

## The Corpus

The examples use Tiny Shakespeare, stored as a single UTF-8 text file, which the download script
puts under `data/real/text/`. Run this once before training (the Lean example reports an error if
the file is missing):

```bash
python3 scripts/datasets/download_example_data.py --tiny-shakespeare
```

To use another text, pass `--data-file path/to/file.txt` instead of `--tiny-shakespeare`. Either
way, the GPT-2 example reads the text through `Text.Corpus.takeUTF8Input`.

## Tokenization

`Text.Tokenizer.byte` maps every UTF-8 byte to one token id in `[0, 256)`, a fixed vocabulary of
256 entries that needs no separate tokenizer download. The runnable GPT example uses all 256 byte
ids, so training and generation share the same vocabulary, and the byte tokenizer decodes generated
ids without a lossy modulo mapping. The model width and context length keep the example small.

The `text_gpt2` command uses GPT-2 BPE files instead. Supply a matching `vocab.json` and
`merges.txt` under `data/real/gpt2/` (the dataset downloader doesn't install tokenizer files). This
command reuses the Tiny Shakespeare corpus downloaded above:

```bash
scripts/lake.sh -Kcuda=true exe torchlean text_gpt2 --device cuda \
  --data-file data/real/text/tiny_shakespeare.txt \
  --bpe-vocab data/real/gpt2/vocab.json \
  --bpe-merges data/real/gpt2/merges.txt \
  --allow-small-data --steps 1 --generate 0
```

It trains from randomly initialized weights. The BPE files define how text is split into tokens,
and the Lean command maps the observed BPE ids into a compact local vocabulary of at most 512
entries (token ids outside that vocabulary map to entry zero). It doesn't load pretrained GPT-2
weights or use the full GPT-2 output vocabulary.

## Next-Token Samples

Each training sample pairs an input with the tokens the model should predict, stored together in a
`Sample.Supervised` value. For GPT-2, the sample holds token ids, `Fin vocabularySize` entries: the
input window and its next tokens, the labels of the loss. The model's output has one row of
vocabulary logits per token position:

```lean
abbrev tokenShape : Shape :=
  [batchSize, contextLength]

abbrev windowShape : Shape :=
  [batchSize, contextLength, vocabularySize]
```

`Data.CausalLM.tokenSample` converts a token tensor whose final axis has length
$\mathtt{seqLen}+1$ into $(x,y)$: the input tokens, and the same window shifted by one position as
the target. Whether the sample is batched depends on the leading shape.

A sample is constructed with:

```lean
def batchSampleFromTokenIds (idsByBatch : Tensor Nat [batchSize, contextLength + 1]) :
    Sample.Supervised (Fin vocabularySize) tokenShape tokenShape :=
  Data.CausalLM.tokenSample [batchSize] contextLength (idsByBatch.map byteIndex)
```

`GPT2.samplesFromCorpus` byte-encodes the corpus once and retains the token tensor in the sample
stream's closure. Each requested sample takes windows from that tensor, then cuts the input ids and
the shifted targets. The stream doesn't re-encode the complete text for every sample,
though its window offsets and space-byte padding determine which tokens each sample contains.

<a id="gpt-2"></a>

## A GPT-Style Causal Transformer

`nn.CausalTransformer.indexed` builds a GPT-style causal Transformer over token ids, a model whose
input is an index tensor (`nn.IndexedModel`): its embedding looks the ids up as indices, on CUDA
too, so no one-hot rows are built or multiplied. The layout follows GPT-2: token embeddings, a stack of attention and feed-forward layers, a final LayerNorm and
an affine vocabulary head. The example uses this architecture with randomly initialized weights, not
pretrained GPT-2 weights. The same configuration also gives the LLaMA decoder through its options
(RMSNorm, the SwiGLU feed-forward network, rotary positions and grouped-query attention).

The model is this Lean definition:

```lean
def model : nn.Builder (nn.IndexedModel tokenShape windowShape (Fin vocabularySize)) :=
  nn.CausalTransformer.indexed
    { sequenceLength := contextLength
      vocabularySize := vocabularySize
      headCount := attentionHeads
      headWidth := attentionHeadWidth
      feedForwardWidth := feedForwardWidth
      layerCount := transformerLayers }
    (batchShape := [batchSize])
```

The configuration describes the Transformer itself. For this training run, `batchShape` supplies
the leading batch shape, and the same constructor also accepts an unbatched sequence or several
leading collection axes. The example's constants are small: a context of 4 tokens, 2 heads of width
2, a feed-forward width of 8 and one layer.

Training uses the same API as the quickstarts (these excerpts use the constants and options
declared in the linked example source):

```lean
let trainer := Trainer.create model <|
  { runtime with
      optimizer := optim.adam { lr := options.training.lr }
      target := .labels tokenShape [] vocabularySize
      objective := .crossEntropy 2 }
let trained ← trainer.train
  (Data.fromIndexStream samples)
  { steps := options.training.steps
    samplesPerStep := options.training.accumulate
    cudaMemorySampleEvery := options.training.cudaMemorySampleEvery
    loadCheckpoint? := options.checkpoint.loadCheckpoint?
    saveCheckpoint? := options.checkpoint.saveCheckpoint? }
trained.printSummary
```

Starting from the parsed `--device` and `--seed` flags, the record update adds the optimizer, the
target and the loss. The target is the next token ids as labels, `.labels tokenShape [] vocabularySize`,
and `.crossEntropy 2` is the cross-entropy above, along axis 2 of
`[batchSize, contextLength, vocabularySize]`, the vocabulary axis. The trainer's type,
`Trainer tokenShape windowShape (.labels tokenShape [] vocabularySize) (some vocabularySize)`,
records that its input is token ids, and `Data.fromIndexStream` builds the dataset of id samples. `TrainOptions.steps` is
required, `samplesPerStep` is the number of dataset items whose gradients are averaged before one
update (the command's `--accumulate` flag; `--batch-size` is the model's batch axis, which this
command fixes), and `cudaMemorySampleEvery` is the number of steps between samples of the CUDA
allocator.
The surrounding code builds a bank of token windows from the corpus, reports predictions before and
after training, saves checkpoints when requested, and samples text from the trained prediction
closure.

## Generation

For generation, the model's score callback goes to `Text.generate`, which keeps the context window,
applies the repetition penalty, and appends the sampled tokens to the prompt. `Text.nextToken`
selects a single token using the same options. For lower-level experiments, `Text.greedy?`,
`Text.topk` and `Text.sample?` work on a tensor of scores (the `?` means selection can fail, for
example if every allowed score is NaN).

`Text.generate` runs the model on the whole window for every new token. A model of
`nn.CausalTransformer` can also decode with key-value caches: `nn.CausalTransformer.Decoder.read`
reads its trained parameter list into the records of `TorchLean.Transformer`, and
`Decoder.decode` runs the prompt and then one position at a time, each block attending to its
cached keys and values, while `Decoder.generate` decodes greedily. On a CPU or CUDA session the
model and one cache per block stay off the tape. `Attention.scaledDotProductAttention_step` proves,
at every scalar type, that the cached attention of the new rows equals the matching rows of the
causal attention of the whole sequence, and `TorchLeanTest.Models.Decode` compares every decoded
logit with the model's forward pass on the whole sequence.

A short CUDA run trains and samples:

```bash
scripts/lake.sh -Kcuda=true exe torchlean gpt2 --device cuda --tiny-shakespeare \
  --steps 300 --windows 32 --lr 0.001 --prompt "ROMEO:" --generate 220 \
  --temperature 0.85 --top-k 24 --repeat-penalty 1.25 --repeat-window 24 \
  --sample-seed 11 --log data/examples/gpt2_trainlog.json
```

For a minimal runtime check, keep the same CUDA path and shrink the workload:

```bash
scripts/lake.sh -Kcuda=true exe torchlean gpt2 --device cuda --tiny-shakespeare \
  --steps 1 --windows 1 --generate 0
```

## Checkpoints

TorchLean's checkpoint format stores the shape-indexed model state in a binary file and preserves
the exact IEEE-754 bit patterns. With `--save-checkpoint`, the GPT-2 command writes a checkpoint.

`gpt2_saved` loads a state pack, checks its checkpoint format and tensor shapes, and samples
without opening an optimizer. If the shape list doesn't match the model, loading fails before the
weights are used. These checks do not establish architecture identity.

<a id="mamba"></a>

## Mamba: A Selective State-Space Model

`TorchLeanExamples.Models.Sequence.Mamba` replaces attention with a recurrent state. Each token
updates the state instead of attending to every previous token, and the model reads next-token
scores from those states. `nn.Mamba.languageModel` is a selective Mamba-1 language model over
token ids: an embedding of the first layer's width, the layers and a vocabulary head. Each recurrent
layer uses a causal depthwise convolution, input-dependent time steps
and B/C vectors, learned negative state rates and a gated readout, all built from the
differentiable operations that CPU and CUDA execution share. The layers are composed directly,
without the normalization and residual connections of the original architecture. No theorem covers
`languageModel`.

The example configures one block of width `modelWidth`:

```lean
abbrev modelConfig : nn.Mamba.Config :=
  { vocabularySize := vocabularySize
    modelWidths := [modelWidth] }

abbrev inputShape : Shape := modelConfig.tokenShape contextLength
abbrev outputShape : Shape := modelConfig.outputShape contextLength

def model : nn.Builder (nn.IndexedModel inputShape outputShape (Fin vocabularySize)) :=
  nn.Mamba.languageModel modelConfig contextLength
```

The input is `[contextLength]` token ids and the output `[contextLength, vocabularySize]` logits, so
the objective is `.crossEntropy 1`, along the vocabulary axis, against the next token ids, with the
same trainer:

```lean
let trainer := Trainer.create model <|
  { runtime with
      optimizer := optim.adam { lr := options.training.lr }
      target := .labels inputShape [] vocabularySize
      objective := .crossEntropy 1 }
let trained ← trainer.train
  (Data.fromIndexStream samples)
  (options.training.toTrainOptions
    (enableLog := false)
    (logTitle := "Mamba text training")
    (logNotes := #[Training.deviceNote runtime, s!"windows={options.windows}",
      Training.cudaMemoryNote runtime options.training.steps
        options.training.cudaMemorySampleEvery]))
trained.printSummary
```

Run it with:

```bash
scripts/lake.sh -Kcuda=true exe torchlean mamba --device cuda --tiny-shakespeare \
  --steps 1 --windows 1 --generate 0
```

## Inspecting Runs in the Lean Editor

Opening `TorchLeanExamples.Models.Sequence.GPT2` or `TorchLeanExamples.Models.Sequence.Mamba` in
VS Code with the Lean Infoview enabled gives interactive views of a run. The widgets display saved
training logs, tensor summaries, inferred shapes and debug traces next to the Lean source. The
training-log widget, documented near the top of `TorchLeanExamples.Models.Sequence.GPT2`, renders a
saved JSON loss log in the Infoview.

Source entry points:

- [`TorchLeanExamples.Models.Sequence.GPT2`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Sequence/GPT2.lean)
- [`TorchLeanExamples.Models.Sequence.GPT2Saved`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Sequence/GPT2Saved.lean)
- [`TorchLeanExamples.Models.Sequence.Mamba`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Sequence/Mamba.lean)
- [Case Studies]({{ '/blueprint/Modern-Architectures-and-Applications/Case-Studies/' | relative_url }})

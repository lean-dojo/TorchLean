# Sequence examples

These are the runnable sequence models: recurrent networks, causal Transformers and GPT-style
language models, Mamba, a LLaMA-style decoder, BERT pretraining and word2vec. They show
tokenization, context length, causal masking, recurrent state and generation options.

## An example

```bash
scripts/lake.sh exe torchlean word2vec --device cpu
```

```text
word2vec (device=cpu): 1024 pairs, 200 steps, negative-sampling loss 0.693154 -> 0.344652, 14 of 16 words score a ring neighbour or themselves highest
```

`word2vec` trains `nn.skipGram` with `Loss.binaryCrossEntropyWithLogits` on a corpus that walks
around a ring of 16 words. The loss starts at `log 2 ≈ 0.693` with all scores zero. Scoring each
pair by the log-odds that the walk and its noise draws give it has an expected loss of about
`0.333`, a population value: the fixed training pairs can be fitted below it. The count at the end
is of the center words whose highest-scored context is the word itself or one step away on the
ring.

## Building and using them

| File | Commands | What it trains |
| --- | --- | --- |
| `Recurrent.lean` | `rnn`, `lstm` | a token embedding, a vanilla RNN or an LSTM cell and a time-distributed head on byte ids |
| `Transformer.lean` | `transformer` | a small causal Transformer on next-byte windows |
| `CharGPT.lean` | `chargpt` | a character-level GPT after Karpathy's lecture, with the presets `smoke` (two updates) and `karpathy` (the lecture's final model) |
| `GPT2.lean`, `GPT2Saved.lean` | `gpt2`, `gpt2_saved` | a byte-level GPT-2-style model that saves a checkpoint, and sampling from that checkpoint |
| `TextGPT2.lean` | `text_gpt2` | a GPT-2-style model on a corpus through GPT-2's BPE tokenizer, on a GPU only |
| `GPTAdder.lean` | `gpt_adder` | minGPT's addition task, on a GPU only |
| `Mamba.lean` | `mamba` | the byte-level `nn.Mamba.languageModel` |
| `BERT.lean` | `bert` | `nn.bert` with masked-LM and next-sentence prediction on sentence pairs of consecutive tokens |
| `Word2Vec.lean` | `word2vec` | skip-gram with negative sampling on a random walk around a ring |
| `LLaMA.lean` | `llama` | a decoder with RMSNorm, RoPE, SwiGLU and grouped-query attention on arithmetic progressions |

`bert`, `word2vec`, `llama` and `gpt_adder` generate their data in Lean, and the first three take
only the runtime flags. The text training commands `rnn`, `lstm`, `transformer`, `chargpt`, `gpt2`
and `mamba` read Tiny Shakespeare with `--tiny-shakespeare` or any UTF-8 file with
`--data-file PATH`, and `gpt2` also the TinyStories validation file with `--tinystories-valid`.
`text_gpt2` reads its corpus from `--data-file PATH` and, given `--finetune-file PATH`, a second
corpus that it fine-tunes on; `gpt2_saved` reads a checkpoint and no corpus. The `--help` of every
command but `bert`, `word2vec` and `llama` lists its flags:

```bash
python3 scripts/datasets/download_example_data.py --tiny-shakespeare
scripts/lake.sh exe torchlean rnn --device cpu --tiny-shakespeare --steps 1
scripts/lake.sh -Kcuda=true exe torchlean chargpt --device cuda --tiny-shakespeare --preset smoke
scripts/lake.sh -Kcuda=true exe torchlean gpt2 --device cuda --tiny-shakespeare \
  --steps 1 --windows 1 --generate 0 --save-checkpoint /tmp/gpt2.state
scripts/lake.sh -Kcuda=true exe torchlean gpt2_saved --device cuda \
  --checkpoint /tmp/gpt2.state --prompt "ROMEO:" --generate 16
scripts/lake.sh -Kcuda=true exe torchlean text_gpt2 --device cuda \
  --data-file data/real/text/tiny_shakespeare.txt --bpe-vocab data/real/gpt2/vocab.json \
  --bpe-merges data/real/gpt2/merges.txt --allow-small-data --steps 1 --generate 0
```

The byte models keep contexts of four tokens: `rnn` and `lstm` read each byte as `b % 8`,
`transformer` as `b % 4`, and `gpt2` and `mamba` keep all 256 byte ids. `chargpt` builds its
alphabet from the corpus. `text_gpt2` loads GPT-2's `vocab.json` and `merges.txt` from the paths
`--bpe-vocab` and `--bpe-merges` give, which the download script does not fetch, and projects the
observed ids into a local vocabulary of 512 entries with `Text.VocabularyProjection`; ids outside
it map to entry zero. Saved parameters are shape-checked before sampling, so their dimensions must
agree with the model's vocabulary and configuration.

Every text command trains a model of token ids through `Trainer.create`: `chargpt`,
`transformer`, `gpt2`, `text_gpt2`, `gpt_adder` and `llama` use `nn.CausalTransformer.indexed`,
`mamba` uses `nn.Mamba.languageModel`, and `rnn` and `lstm` put `nn.embedded` in front of the
recurrent stack. Their batches hold `Tensor (Fin vocab)` token ids, which the trainer passes to the
objective as data (`indices := some vocab`). `Tensor.checkIndices` checks a `Tensor Nat` from a
tokenizer against the vocabulary before the model runs, and the embedding gathers table rows, so no
one-hot vectors are allocated or multiplied. `GPT2.samplesFromCorpus` tokenizes the corpus once and
cuts each window's input and shifted target when a batch asks for it. The generating commands share the sampling loop of `TorchLean.NN.Text.Generation`.

`GPT2BlockBound.lean` is a theorem file, not a command. `sqrt_sum_sq_block_sub_le` evaluates the
Transformer block rounding bound of `TorchLean/Verify/RuntimeApprox/TransformerBlock.lean` at the
sizes of GPT-2 small, under the nearest rounding of
`TorchLean/Verify/RuntimeApprox/TransformerBlock/Nearest.lean` in `binary32` and `binary64`. By
`nearest_block_eq_forward` it covers the op-table block run at `Rounded format`.

The text training commands, `text_gpt2` and `gpt_adder` write a `TrainLog` JSON with
`--log PATH`. `gpt2_saved` takes no `--log` and prints its samples, and `bert`, `word2vec` and
`llama` print their results. Generated text is a preview.
The commands prove nothing about the models they train. Time-series forecasting with an LSTM is
`../Supervised/LSTMRegression.lean`, a supervised task.

## Documentation

The module docstring of each file gives its model, data and references, and
[`../README.md`](../README.md) lists the other model families. The causal-mask, KV-cache and
tokenizer contracts are stated in `TorchLean/` and in
[`TorchLeanExamples/BugZoo`](../../BugZoo/README.md).

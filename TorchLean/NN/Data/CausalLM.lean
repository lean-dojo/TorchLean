/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Text.Tokenizer
public import TorchLean.NN.Data.Dataset -- shake: keep

/-!
# Text Datasets

Causal language-model samples of token ids from token tensors and text. A window of
`sequenceLength + 1` tokens yields an input and a next-token target, each of length
`sequenceLength`. `tokenSample` splits windows, `tokenBatch` draws seeded batches from a token
corpus, and `byteSample`, `byteSamples` and `byteBatch` build samples from UTF-8 bytes. Every sample
holds token ids in `Fin vocabularySize`, the input of an indexed model (`nn.IndexedModel`), whose
embedding reads them as indices, and the labels of its next-token cross entropy
(`Data.fromIndexStream`).
-/

@[expose] public section

namespace TorchLean

namespace Data

namespace CausalLM

/--
Split exact `(sequenceLength + 1)` token windows into causal-LM input and target tensors.

For a window $[t_0,t_1,\ldots,t_{\mathrm{sequenceLength}}]$, the model input is
$[t_0,\ldots,t_{\mathrm{sequenceLength}-1}]$ and the target is
$[t_1,\ldots,t_{\mathrm{sequenceLength}}]$. Corpus readers perform any requested padding before
constructing this tensor, so the split itself cannot invent or discard tokens.
-/
def tokenSample {β : Type} [TorchLean.Storage β]
    (batchShape : Shape) (sequenceLength : Nat)
    (window : Tensor β (batchShape ++ [sequenceLength + 1])) :
    Sample.Supervised β (batchShape ++ [sequenceLength])
      (batchShape ++ [sequenceLength]) :=
  { input := Tensor.mapLeading batchShape
      (fun row : Tensor β [sequenceLength + 1] => Tensor.ofFn fun position : Fin sequenceLength =>
        row[position.castSucc]) window
    target := Tensor.mapLeading batchShape
      (fun row : Tensor β [sequenceLength + 1] => Tensor.ofFn fun position : Fin sequenceLength =>
        row[position.succ]) window }

/--
Draw a causal-language-model batch of token indices from a tensor corpus, with windows chosen by
`seed` and `step` and padded with `paddingTokenId` past the end.

Each drawn token is checked against `vocabularySize` here, so the input and next-token target are
`Fin vocabularySize` tensors and model code has no out-of-range token case.
-/
def tokenBatch {tokenCount : Nat}
    (vocabularySize batchSize sequenceLength : Nat)
    (tokens : Tensor Nat [tokenCount])
    (seed step : Nat)
    (paddingTokenId : Nat := 0) :
    Except String
      (Sample.Supervised
        (Fin vocabularySize)
        [batchSize, sequenceLength]
        [batchSize, sequenceLength]) := do
  let tokenWindows :=
    Text.Corpus.randomTokenBatch
      tokens batchSize sequenceLength seed step (paddingTokenId := paddingTokenId)
  let boundedTokens ← TorchLean.Tensor.checkIndices vocabularySize tokenWindows
  pure (tokenSample [batchSize] sequenceLength boundedTokens)

/--
Build one unbatched causal-language-model sample of token ids from the first `sequenceLength + 1`
UTF-8 bytes of `text`, padded with `0` when the text is shorter, each byte mapped by `encodeToken`.
-/
def byteSample
    (sequenceLength vocabularySize : Nat)
    (encodeToken : Nat → Fin vocabularySize)
    (text : String) :
    Sample.Supervised (Fin vocabularySize) [sequenceLength] [sequenceLength] :=
  let bytes := text.toUTF8
  let tokens :=
    (Text.byteTokenWindow bytes (sequenceLength + 1)).map encodeToken
  tokenSample [] sequenceLength tokens

/--
Build an indexed stream of `windowCount` causal-language-model samples of token ids from evenly
spaced byte windows of `text`.

Offsets count UTF-8 bytes, as in `byteSample`, and `Text.byteTokenWindow` pads a short corpus
with `paddingTokenId`. Samples are built on access. For supervised training, wrap the stream with
`Data.fromIndexStream`.
-/
def byteSamples
    (sequenceLength vocabularySize : Nat)
    (encodeToken : Nat → Fin vocabularySize)
    (windowCount : Nat)
    (text : String) (paddingTokenId : Nat := 0) :
    SampleStream
      (Sample.Supervised (Fin vocabularySize) [sequenceLength] [sequenceLength]) :=
  let bytes := text.toUTF8
  let offsets :=
    Text.Corpus.evenlySpacedOffsets bytes.size sequenceLength windowCount
  SampleStream.mk windowCount fun index =>
    let offset := offsets[index]
    let tokens :=
      (Text.byteTokenWindow bytes (sequenceLength + 1) (offset := offset)
        (paddingTokenId := paddingTokenId)).map encodeToken
    tokenSample [] sequenceLength tokens

/--
Repeat the `byteSample` window of `text` across `batchSize` rows to form one batched
causal-language-model sample of token ids.
-/
def byteBatch
    (batchSize sequenceLength vocabularySize : Nat)
    (encodeToken : Nat → Fin vocabularySize)
    (text : String) :
    Sample.Supervised (Fin vocabularySize) [batchSize, sequenceLength]
      [batchSize, sequenceLength] :=
  let sample := byteSample sequenceLength vocabularySize encodeToken text
  { input := Tensor.repeatAxis 0 batchSize sample.input
    target := Tensor.repeatAxis 0 batchSize sample.target }

end CausalLM

end Data

end TorchLean

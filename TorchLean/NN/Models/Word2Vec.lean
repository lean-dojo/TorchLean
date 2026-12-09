/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Loss

/-!
# word2vec: skip-gram with negative sampling

The skip-gram model (Mikolov et al. 2013a) learns two vectors per word, `v_w` when `w` is the
center word and `u_w` when it is a context word, so that the context words of a corpus window
score high against its center: the score of a pair is `⟨u_context, v_center⟩`. Negative sampling
(Mikolov et al. 2013b, Section 2.2, eq. (4)) replaces the softmax over the vocabulary by a logistic
regression that tells each observed pair from `k` pairs whose context is drawn from the noise
distribution, the unigram distribution to the power `3/4`:

`log σ(⟨u_o, v_c⟩) + Σ_{i=1}^{k} log σ(-⟨u_{n_i}, v_c⟩)`.

`nn.skipGram vocabularySize embeddingWidth pairs` scores a batch of `pairs` pairs from two data
inputs of bounded word ids, the center words and the context words. A center table and a context
table of `embeddingWidth` columns, each an `nn.embedding` looked up at its own words
(`functional.embedding`), give `v` and `u`, and the score is their row-wise dot product. The negated
objective above, averaged over the pairs, is `Loss.binaryCrossEntropyWithLogits` of the scores
against the label `1` of an observed pair and `0` of a noise pair, since `-log σ(x)` is
`softplus(-x)` and `-log σ(-x)` is `softplus(x)`. The center table starts uniform in
`±1/(2 · embeddingWidth)` and the context table at zero, as in the original C implementation, and
the gradients come from the autograd tape. Subsampling of frequent words and the noise distribution
belong to the data.

References:

- T. Mikolov, K. Chen, G. Corrado and J. Dean, "Efficient Estimation of Word Representations in
  Vector Space", ICLR 2013 workshop. https://arxiv.org/abs/1301.3781
- T. Mikolov, I. Sutskever, K. Chen, G. Corrado and J. Dean, "Distributed Representations of Words
  and Phrases and their Compositionality", NIPS 2013. https://arxiv.org/abs/1310.4546
-/

@[expose] public section

namespace TorchLean

open Ops

namespace nn

namespace SkipGram

/-- The row-wise dot products `⟨u_i, v_i⟩` of `center` and `context`. -/
def score {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {pairs width : Nat}
    (center context : Ref (m := m) (α := α) [pairs, width]) :
    m (Ref (m := m) (α := α) [pairs]) := do
  let products ← Ops.apply (m := m) (α := α) (.mul (s := [pairs, width])) (center, context, ())
  functional.sum (m := m) (α := α) products (some [⟨1, by simp⟩])

/--
The skip-gram scores of `pairs` pairs from a center table `v` and a context table `u`: the lookups
of the two tables at the two data inputs, the center words and the context words, and their
row-wise dot products `⟨u_context, v_center⟩`. The state is the center table, then the context
table, each with its own initializer, role and validation.
-/
def model {vocabularySize embeddingWidth : Nat} (pairs : Nat)
    (center context : Embedding vocabularySize embeddingWidth) :
    Model [] [[pairs], [pairs]] (Fin vocabularySize) [pairs] :=
  { kind := s!"SkipGram({vocabularySize}, {embeddingWidth})"
    stateShapes := [[vocabularySize, embeddingWidth], [vocabularySize, embeddingWidth]]
    init := .cons (Embedding.init center) (.cons (Embedding.init context) .nil)
    roles := .cons (Embedding.role center) (.cons (Embedding.role context) .nil)
    validateConfig := do
      Embedding.validateConfig center
      Embedding.validateConfig context
    forward := fun _ {α} _ _ {m} _ _ centerTable contextTable centers contexts =>
      ((do
        let v ← functional.embedding (m := m) (α := α) centers centerTable
        let u ← functional.embedding (m := m) (α := α) contexts contextTable
        score (m := m) (α := α) v u) : m (Ref (m := m) (α := α) [pairs])) }

end SkipGram

/--
word2vec's skip-gram scores `⟨u_context, v_center⟩` of `pairs` pairs, whose center words and
context words are the two data inputs, from a center table `v` and a context table `u` of
`vocabularySize` rows and `embeddingWidth` columns (`SkipGram.model`). The center table starts
uniform in `±1/(2 · embeddingWidth)` and draws its seed first, the context table at zero. Train it
with `Loss.binaryCrossEntropyWithLogits` against the label `1` of an observed pair and `0` of a
noise pair, the labels a value input of the objective (`nn.Model.Objective.fromLoss`). PyTorch has
no word2vec; gensim's analogue is `Word2Vec(vector_size=embeddingWidth, sg=1, negative=k)`, whose
`wv` is the center table.

Example:
```lean
-- Batches of 64 pairs over a vocabulary of 16 words, embedded in 8 dimensions.
def model : nn.Builder (nn.Model [] [[64], [64]] (Fin 16) [64]) :=
  nn.skipGram 16 8 (pairs := 64)
```
-/
def skipGram (vocabularySize embeddingWidth pairs : Nat) :
    Builder (Model [] [[pairs], [pairs]] (Fin vocabularySize) [pairs]) :=
  fun stream =>
    let (center, afterCenter) := embedding vocabularySize embeddingWidth
      { weightInit := .uniform (-0.5 / embeddingWidth.toFloat) (0.5 / embeddingWidth.toFloat) }
      stream
    let (context, afterContext) :=
      embedding vocabularySize embeddingWidth { weightInit := .zeros } afterCenter
    (SkipGram.model pairs center context, afterContext)

end nn

end TorchLean

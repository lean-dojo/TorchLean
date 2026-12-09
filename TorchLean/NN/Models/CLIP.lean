/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Loss
public import TorchLean.Tensor.LinearAlgebra.Identity

/-!
# CLIP: contrastive two-tower learning

CLIP (Radford et al., Section 2.3) trains an image encoder and a text encoder together so that
their embeddings agree on the pairs that belong together. On a batch of `n` pairs, the towers map
image `i` to `u_i` and text `j` to `v_j` in one embedding space, and the logits are the cosine
similarities scaled by the learned inverse temperature `exp(logitScale)`:

`logits[i, j] = exp(logitScale) · ⟨u_i / ‖u_i‖, v_j / ‖v_j‖⟩`.

Row `i` scores image `i` against every text of the batch and column `j` scores text `j` against
every image, and pair `i` is the class of row `i` and of column `i`. `Loss.clip` is the symmetric
cross-entropy over the two directions, the mean of the cross-entropy of the rows and that of the
columns, as the pseudocode of Figure 3 and `clip_loss` of Hugging Face's `CLIPModel`.

`nn.clip imageTower textTower` is the two-tower model on a batch `[n, imageFeatures +
textFeatures]` whose row `i` holds the features of image `i` followed by those of text `i`. It
narrows each row to the two inputs (`nn.Layer.narrow`), runs the towers, which may be any
models of the same embedding width such as `nn.mlp`, normalizes the embeddings
(`nn.functional.normalize`) and returns the logits `[n, n]`, `logits_per_image` of `CLIPModel`; its
transpose is `logits_per_text`. The name `clip` alone is PyTorch's alias of `clamp`. `logitScale` is
a scalar parameter that starts at `log(1 / 0.07)`, as in the paper, and is not clamped at
`log 100`. Gradients of the loss come from the autograd tape, through the towers, the
normalization and the temperature.

Reference:

- A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell,
  P. Mishkin, J. Clark, G. Krueger and I. Sutskever, "Learning Transferable Visual Models From
  Natural Language Supervision", ICML 2021. https://arxiv.org/abs/2103.00020
-/

@[expose] public section

namespace TorchLean

open Ops

namespace nn

namespace CLIP

/-- The cosine similarities `⟨u_i / ‖u_i‖, v_j / ‖v_j‖⟩` of the rows of `image` and `text`. -/
def similarity {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {pairs width : Nat}
    (image text : Ref (m := m) (α := α) [pairs, width]) :
    m (Ref (m := m) (α := α) [pairs, pairs]) := do
  let image ← functional.normalize (m := m) (α := α) image ⟨1, by simp⟩
  let text ← functional.normalize (m := m) (α := α) text ⟨1, by simp⟩
  let text ← Ops.apply (m := m) (α := α)
    (.permute (Shape.adjacentSwap [pairs, width] 0) [width, pairs]
      (Shape.permute_adjacentSwap [pairs, width] 0).symm) (text, ())
  Ops.apply (m := m) (α := α)
    (.matmul (batchA := []) (batchB := []) (batch := []) (m := pairs) (n := width) (p := pairs)
      false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)) (image, text, ())

/-- `exp(logScale) · x`. -/
def scaleByExp {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {rows columns : Nat}
    (logScale : Ref (m := m) (α := α) Shape.scalar)
    (x : Ref (m := m) (α := α) [rows, columns]) :
    m (Ref (m := m) (α := α) [rows, columns]) := do
  let scale ← Ops.apply (m := m) (α := α) (.exp (s := Shape.scalar)) (logScale, ())
  functional.mul (m := m) (α := α) x scale

/-- The logits `exp(logitScale) · x` of the similarities `x`, the scalar parameter `logitScale`
starting at `init`. PyTorch analogue: `CLIPModel.logit_scale`. -/
def logitScale (pairs : Nat) (init : Float := Float.log (1 / 0.07)) :
    Layer [pairs, pairs] [pairs, pairs] where
  kind := "LogitScale"
  stateShapes := [Shape.scalar]
  init := .cons (.tensor (Tensor.scalar init)) .nil
  validateConfig :=
    if init.isFinite then pure ()
    else .error s!"LogitScale: initial value must be finite, got {init}"
  forward := fun _ {α} _ _ {m} _ _ logScale x => scaleByExp (m := m) (α := α) logScale x

end CLIP

/--
CLIP's two-tower model on a batch of `pairs` pairs, each row the features of an image followed by
those of its text: `imageTower` reads the first `imageFeatures` columns and `textTower` the other
`textFeatures`, and the output is `logits_per_image`, `exp(logitScale)` times the cosine
similarities of their embeddings. The parameters are the image tower's, the text tower's and
`logitScale`, which starts at `logitScaleInit`. PyTorch analogue: Hugging Face's
`CLIPModel(...).logits_per_image`.

Example:
```lean
-- Sixteen pairs of an 8-feature image and a 6-feature text, both towers MLPs onto 16 dimensions.
def model : nn.Builder (nn.Sequential [16, 8 + 6] [16, 16]) := do
  let image ← nn.mlp 8 16 { hiddenWidths := [32] } (batchShape := [16])
  let text ← nn.mlp 6 16 { hiddenWidths := [32] } (batchShape := [16])
  pure (nn.clip image text)
```
-/
def clip {pairs imageFeatures textFeatures width : Nat}
    (imageTower : Sequential [pairs, imageFeatures] [pairs, width])
    (textTower : Sequential [pairs, textFeatures] [pairs, width])
    (logitScaleInit : Float := Float.log (1 / 0.07)) :
    Sequential [pairs, imageFeatures + textFeatures] [pairs, pairs] :=
  compose
    (Layer.combineBranches "CLIP"
      (compose
        (Layer.narrow (s := [pairs, imageFeatures + textFeatures]) ⟨1, by simp⟩ 0 imageFeatures
          (by simp [Shape.extent]))
        imageTower)
      (compose
        (Layer.narrow (s := [pairs, imageFeatures + textFeatures]) ⟨1, by simp⟩ imageFeatures
          textFeatures (by simp [Shape.extent]))
        textTower)
      fun {α} _ _ {m} _ _ image text => CLIP.similarity (m := m) (α := α) image text)
    (CLIP.logitScale pairs logitScaleInit)

end nn

namespace Loss

/-- CLIP's symmetric contrastive loss of the logits `[n, n]` of `n` pairs, row `i` image `i`
against the texts and column `j` text `j` against the images: the mean of the cross-entropy of
the rows and that of the columns, each taking the diagonal entry as the class and averaged over
the `n` rows or columns. Hugging Face's `clip_loss` (PyTorch has no CLIP loss). -/
def clip {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n : Nat}
    (logits : Ref (m := m) (α := α) [n, n]) : m (Ref (m := m) (α := α) Shape.scalar) := do
  let targets ← Ops.const (m := m) (α := α) (Tensor.eye n)
  let imageLoss ← crossEntropy (m := m) (α := α) 1 logits (.weights targets)
  let textLoss ← crossEntropy (m := m) (α := α) 0 logits (.weights targets)
  let total ← Ops.apply (m := m) (α := α) (.add (s := Shape.scalar)) (imageLoss, textLoss, ())
  Ops.apply (m := m) (α := α) (.scale (s := Shape.scalar))
    (total, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar ((1 / 2 : ℚ) : α))), ())

end Loss

end TorchLean

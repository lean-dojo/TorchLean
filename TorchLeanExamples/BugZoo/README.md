# BugZoo

BugZoo collects small checked case studies of common neural-network failure modes. Many ML bugs
are not crashes: the code returns tensors, logits, losses or tokens that do not mean what the user
intended. Each case study states the TorchLean contract for one such failure, for example a shape
contract, a mask theorem, a cache invariant or a tokenizer boundary. Most start from a public
upstream issue, the upstream documentation or a published bug study, linked under Documentation.
`LayerNormAxis.lean` and `ConstantSlice.lean` start from a degenerate case of normalization that
native kernels can still get wrong.

| BugZoo file | Motivation | TorchLean contract |
| --- | --- | --- |
| `BatchNorm.lean` | CRADLE reports a CNTK/Keras BatchNorm backend bug that places epsilon outside the square root. LEMON finds BatchNormalization moving-stat bugs and NaN-producing BatchNorm layers. | The BatchNorm formula, epsilon placement, and eval-time running statistics become explicit Lean objects instead of ambient framework state. |
| `AttentionMask.lean` | Reported PyTorch `MultiheadAttention` bugs ignore the causal mask or return NaN for fully masked heads when `need_weights` is set. Attention masks are also easy to get wrong by polarity, layout, or finite sentinel values standing in for $-\infty$. | A strict future position gets the score `⊥`, so it adds nothing to the softmax numerator (`exp_causalScore`). |
| `KVCache.lean` | LLM engines have real cache management bugs: shifted caches, wrong positions, shape/config mismatches, and resource/cache scheduling faults. | After `KVCache.append` the appended key and value are the last entries, and every earlier position keeps its key and value (`append_last_key`, `append_last_value`, `append_past`). |
| `RoPEPosition.lean` | LLM inference engine studies report RoPE/position mismatches alongside cache and tokenizer/config bugs. | Decode positions are explicit schedules: appending a token puts its position, by default the next one, in the last slot (`append_last`), with no ambient mutable state. |
| `Tokenizer.lean` | Tokenizer/config mismatches can silently disagree about vocabulary size or special token IDs before tensors ever reach the model. | Token IDs are represented as `Fin vocabularySize`, making out-of-vocabulary IDs unrepresentable inside the verified fragment. |
| `Broadcasting.lean` | Tensor shape faults are common, and many wrong broadcasts do not crash. | Shape-indexed tensors make intended axes part of the type/spec instead of relying on late runtime checks. |
| `StableLoss.lean` | TensorFuzz targeted rare numerical failures and broken losses. Numerical studies repeatedly find bad domains for `log`, `sqrt`, division, and reductions. | Stable loss and domain-sensitive ops become named specs with stated finite value obligations. |
| `IgnoredLabel.lean` | PyTorch issue #75181 reports `CrossEntropyLoss(ignore_index=...)` returning `nan` when every target is ignored. | A local helper makes an ignored label contribute zero and names one empty-reduction policy, an epsilon-shifted mean. TorchLean's cross-entropy losses take no ignore mask. |
| `AutogradDomain.lean` | PyTorch's autograd docs show that masking after `x / 0` can still leave `nan` gradients because the undefined division remains in the backward graph. | The reference expression shifts the denominator by epsilon before masking. Nonzero denominators and finite runtime values remain obligations. |
| `LayerNormAxis.lean` | LayerNorm with `normalized_shape=(1,)` is a constant function of its input, since the mean is the input and the variance is zero. A native kernel can still return a nonzero scale gradient here, or an output other than the bias. | The one-feature LayerNorm contract says the output is the bias, with zero input gradient and zero scale gradient. |
| `ConstantSlice.lean` | On a constant slice, LayerNorm, GroupNorm, InstanceNorm and BatchNorm have zero normalized activation, whatever axes define the slice. A native kernel computes the slice statistics in floating point and can still miss the bias on a large constant slice, even when its saved mean equals the input. | Over the reals, `Tensor.batchNorm` on a tensor whose entries all equal `x`, with running mean `x` and running variance zero, returns the bias in every entry. On the same input, the reverse rule `BatchNorm.runningBackward` gives a zero scale gradient. |

## An example

```lean
import TorchLeanExamples.BugZoo.AttentionMask
open TorchLean TorchLeanExamples.BugZoo.AttentionMask

-- Under the causal mask, a score at a strictly later position has the value `⊥`, so it adds
-- nothing to the softmax numerator.
example {n : Nat} (scores : Tensor ℝ [n, n]) (i j : Fin n) (h : i.val < j.val) :
    EReal.exp (causalScore scores i j) = 0 :=
  exp_causalScore scores i j h
```

## Building and using them

The case studies are checked when they build and have no executables of their own.
`scripts/lake.sh build TorchLeanExamples.BugZoo.AttentionMask` builds one, and
`scripts/lake.sh build TorchLeanExamples` builds them with the other examples. Open a file in Lean's
infoview to read its definitions and theorem statements.

The [Geometry3D example](../Verification/Geometry3D/README.md) is the 3D camera-projection case
study, for camera convention mismatches, negative depth, swapped `xyxy` layouts and projected boxes
that miss their 2D claims. Its checker runs as `scripts/lake.sh exe verify -- camera-box3d-cert`,
which `verify -- all` includes.

## Documentation

The guide's [BugZoo page][guide] walks through each entry, and its Compiler Boundary section
covers the lowering theorem `IR.lowerForward_eq_ok`. The case studies are motivated by published
bug studies and systems reports:

- [CRADLE](https://www.cs.purdue.edu/homes/lintan/publications/cradle-icse19.pdf):
  cross-backend validation finds backend semantic bugs including BatchNorm epsilon placement.
- [LEMON](https://lingming.cs.illinois.edu/courses/cs598ast-f20/paper-dnn-lib-testing.pdf):
  model-generation testing finds library inconsistencies, moving-statistics errors, and NaN bugs
  localized to BatchNormalization.
- [TensorFuzz](https://arxiv.org/abs/1807.10875): coverage-guided fuzzing targeted rare numerical
  errors and neural network debugging failures.
- [PyTorch MultiheadAttention issue #99282](https://github.com/pytorch/pytorch/issues/99282):
  `is_causal=True` is ignored when `need_weights=True`.
- [PyTorch MultiheadAttention issue #160064](https://github.com/pytorch/pytorch/issues/160064):
  fully masked attention heads produce NaNs when attention weights are requested.
- [PyTorch CrossEntropyLoss issue #75181](https://github.com/pytorch/pytorch/issues/75181):
  a batch whose labels are all `ignore_index` gives `nan`.
- [PyTorch autograd
  notes](https://docs.pytorch.org/docs/main/notes/autograd.html#division-by-zero-in-autograd):
  masking after division by zero does not remove the undefined operation from the backward graph.
- [Tensor shape faults](https://doi.org/10.1145/3533767.3534383) (Wu, Shen and Chen, ISSTA 2022):
  SFData, a corpus of 146 crashing tensor-shape bugs, with missing batch dimensions as a
  representative pattern.
- [Numerical bugs in deep learning programs](https://doi.org/10.1145/3551349.3559561) (Wang et
  al., ASE NIER 2022): a missing `keep_dims=True` that broadcasting turns into a wrong loss, and
  invalid domains for `log`, `sqrt`, division and `exp`.
- [FreeFuzz](https://github.com/ise-uiuc/FreeFuzz) and
  [NNSmith](https://arxiv.org/abs/2207.13066): fuzzing and generated valid models expose
  framework/API and compiler semantic mismatches.
- [DL compiler bug studies](https://haoyang9804.github.io/papers/fse21.pdf): wrong-code bugs call
  for semantic oracles alongside crash tests.
- [PyTorch compiler correctness study](https://arxiv.org/abs/2604.08720): silent `torch.compile`
  correctness bugs can produce incorrect outputs without exceptions, crashes, or warnings.
- [Mobile deployment fault studies](https://arxiv.org/abs/2101.04930): model conversion fails
  through shapes, tensor names, unsupported ops, version mismatches, and registration details.
- [LLM inference engine bug studies](https://arxiv.org/abs/2506.09713): serving stacks fail through
  cache, RoPE, tokenizer/config, resource, batching, and multi-device boundaries.
- 3D projection glue reports including
  [PyTorch3D #522](https://github.com/facebookresearch/pytorch3d/issues/522),
  [PyTorch3D #596](https://github.com/facebookresearch/pytorch3d/issues/596),
  [PyTorch3D #1105](https://github.com/facebookresearch/pytorch3d/issues/1105),
  [PyTorch3D #1183](https://github.com/facebookresearch/pytorch3d/issues/1183),
  [PyTorch3D #1427](https://github.com/facebookresearch/pytorch3d/issues/1427),
  [Detectron2 #2402](https://github.com/facebookresearch/detectron2/issues/2402),
  [Omni3D #60](https://github.com/facebookresearch/omni3d/issues/60), and
  [BlenderProc #1150](https://github.com/DLR-RM/BlenderProc/issues/1150):
  camera conventions, tensor layouts, and bbox projection checks.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Software-Bugs-and-Case-Studies/BugZoo-Catalog/

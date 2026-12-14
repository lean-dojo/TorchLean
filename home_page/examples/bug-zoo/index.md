---
title: Bug Zoo
---

# Bug Zoo

Many failures in ML software don't crash. The program returns a tensor, a loss or a token sequence,
and it computes something other than the intended function. The Bug Zoo collects small case studies
of such failures. Each one states the intended behavior as a Lean specification, shows how an
implementation departs from it, proves a property of the specification, and names the runtime
assumptions that remain outside the proof.

The material comes in two kinds. The files in
[`TorchLeanExamples/BugZoo`](https://github.com/lean-dojo/TorchLean/tree/main/TorchLeanExamples/BugZoo)
are case studies of documented failure classes (attention masks, key/value caches, positions,
tokenizers, normalization, losses, autograd domains and broadcasting), drawn from published bug
studies and framework reports. The floating-point files transcribe specific formulas from existing
libraries and give, for each, an input on which the kernel checks that the formula fails in an IEEE
format.

Formalizing operators and comparing frameworks against TorchLean's reference semantics, we have
found bugs across major libraries such as NVIDIA's, PyTorch, AWS, tinygrad, JAX and Python itself.
The guide's
[BugZoo Catalog]({{ '/blueprint/Software-Bugs-and-Case-Studies/BugZoo-Catalog/' | relative_url }})
goes through each entry of this page in more detail.

## Attention and Autoregressive Decoding

A causal mask should give every future key exactly zero attention weight. Implementations get this
wrong in two common ways. A flipped mask polarity allows the future keys instead of blocking them.
A finite sentinel $c$ in place of $-\infty$ gives each blocked key the weight $e^{c}/Z$ over the
reals, which is positive, so the weight is zero only after floating-point underflow, and it is far
from zero when the allowed logits are themselves close to $c$.
[`AttentionMask.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/BugZoo/AttentionMask.lean)
uses hard-mask semantics and proves that every strict-future attention weight is zero.

Incremental decoding has a different invariant: a key/value cache must hold the same keys and
values that full-sequence attention would see, at the same positions.
[`KVCache.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/BugZoo/KVCache.lean)
proves that an append places the new key and value last and leaves every earlier entry unchanged,
and
[`RoPEPosition.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/BugZoo/RoPEPosition.lean)
proves that appending a token puts the supplied position, by default the next one, in the last
slot. The cache update and the position schedule are stated separately from the generation loop.
For the attention core, `Attention.scaledDotProductAttention_step` in
`TorchLean.NN.Attention.KVCache` proves that cached attention gives the rows of the full causal
attention.

## Data, Batches, and Normalization

A checkpoint may expect one vocabulary or special-token convention while the data loader supplies
another.
[`Tokenizer.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/BugZoo/Tokenizer.lean)
types imported token ids as `Fin vocabularySize`, so the vocabulary bound is part of the object
passed to the network. Tokenizer identity and the meaning of special tokens still need their own
agreement checks.

Batching should change throughput, not the prediction for an individual sample.
[`Tensor.unstack_mapLeading`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Tensor/Operations.lean)
states that selecting a row from a batched reference run agrees with evaluating that row alone.
The theorem concerns independent row-wise evaluation. Relating a batching kernel to that reference
is a separate obligation.

Normalization layers carry state and have degenerate cases. Batch normalization uses learned affine
parameters and running statistics at inference time, and the placement of $\varepsilon$ matters:
with $x = 1$, zero mean and variance, unit scale and $\varepsilon = 4$, the formula
$(x - \mu)/(\sqrt{\sigma^2} + \varepsilon)$ gives $1/4$ where the intended
$(x - \mu)/\sqrt{\sigma^2 + \varepsilon}$ gives $1/2$, and `BatchNorm.lean` proves the two differ.
With fixed inference statistics, the same file proves that batch normalization is one affine map
$x \mapsto x \cdot \mathrm{scale} + \mathrm{bias}$ for every input. Layer normalization over a
one-feature axis has mean $x$ and variance zero, so its output is the bias and its scale and input
gradients are zero. These identities hold over the reals, and floating-point kernels can leave
nonzero residuals.

## Losses and Floating-Point Formulas

Some failures come from the domain of a formula. Masking a quotient after the division doesn't
remove a division by zero from the backward graph, and a direct implementation of a logit loss can
overflow where its stable form is finite. `AutogradDomain.lean` and `StableLoss.lean` make the
denominator policy and the stable formula explicit before reverse mode is considered. Adding
$\varepsilon$ shifts a denominator but doesn't make every input safe: a denominator of
$-\varepsilon$ still becomes zero.

Other formulas fail from rounding alone.
[`RoundingBugs.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/DeepDives/Floats/RoundingBugs.lean)
takes standard formulas, such as max-shifted softmax cross-entropy, the cosine loss and the
probability clamp at $1 - \varepsilon$. At the logits $[9, -9, -9]$ with target $0$, the
max-shifted formula rounds $1 + 2e^{-18}$ to one in binary32, so the loss and the target gradient
come out zero. For each formula, the kernel checks an input on which it fails, and a theorem covers
the stable formula TorchLean computes.
[`LibraryBugs.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/DeepDives/Floats/LibraryBugs.lean)
and its two continuations,
[`SurvivalComplement.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/DeepDives/Floats/ProbBugs/SurvivalComplement.lean)
and
[`FocalPower.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/DeepDives/Floats/LossBugs/FocalPower.lean),
do the same for formulas from PyTorch, JAX, Hugging Face Transformers, TRL, Stable-Baselines3,
diffusers, PyTorch Geometric, TensorFlow Probability, torchvision and xLSTM. Each failing formula
sits beside a formula with the same real value that doesn't fail there. These files check the
formulas as written in Lean. They don't establish that an installed library executes exactly these
operations.

Real-number proofs don't automatically describe a binary32 run. FloatLib's theorems for native
import and export, finite-input addition and subtraction, and square root relate the two directly
(see [Two Theorems in Detail](#two-theorems-in-detail)). Conformance of external compilers and
native kernels remains a separate obligation.

## Camera Geometry

The geometry case starts from tensors exported by a 3D detector. Lean recomputes the camera
projection and the projected depth, then checks that the reported two-dimensional box, expanded by
its stated tolerance, encloses every projected corner. That is a check of the exported geometry,
not of the detector's ability to identify the right object. The
[3D vision example]({{ '/examples/3d-vision/' | relative_url }}) describes the certificate.

## Building the Examples

Building the collection checks every Lean example:

```bash
scripts/lake.sh build TorchLeanExamples
```

The geometry case also has a registered certificate checker:

```bash
scripts/lake.sh exe verify -- camera-box3d-cert
```

The other entries are read through their checked Lean definitions and theorems. A separate
command, `scripts/lake.sh exe verify -- all`, runs the five bundled checks opted in through
`includeInAll` and leaves out external, interactive and longer workflows (`verify -- list` shows
the complete registry).

## Catalog

| Source file | Failure class | Formal statement |
| --- | --- | --- |
| `AttentionMask.lean` | Causal masks, mask polarity, finite sentinels standing in for $-\infty$ | Future positions receive exactly zero attention weight under hard-mask semantics (`exp_causalScore`, `Softmax.innermost_causalMask_eq_zero`). |
| `KVCache.lean` | Shifted or malformed key/value caches in autoregressive decoding | The appended key and value are the last cache entries, and earlier entries are unchanged (`append_last_key`, `append_last_value`, `append_past`). |
| `RoPEPosition.lean` | Off-by-one or mismatched rotary/absolute positions | Appending a token puts its position, by default the next one, in the last slot (`append_last`). |
| `Tokenizer.lean` | Vocabulary-size and special-token mismatches | Imported token ids inhabit `Fin vocabularySize` (`Tokenizer.token_lt_vocabulary`). |
| `BatchNorm.lean` | BatchNorm formula and state mistakes | Epsilon outside the square root differs from the intended formula (`outsideSqrt_ne_insideSqrt`), and inference-time BatchNorm is one affine map (`RunningStats.batchNorm_affine`). |
| `LayerNormAxis.lean` | One-feature LayerNorm corner cases | Over the reals, one-feature LayerNorm outputs the bias, and its backward rule returns zero scale and input gradients (`affine_eq_bias`, `scaleGrad_eq_zero`, `inputGrad_eq_zero`). |
| `ConstantSlice.lean` | Cancellation in normalization kernels on constant slices | Over the reals, `Tensor.batchNorm` of the constant tensor `x` with running mean `x` and running variance zero returns the bias, and a scalar identity gives a zero scale-gradient term (`normalize_const`, `scaleGrad_eq_zero`). |
| `IgnoredLabel.lean` | All-ignored cross-entropy reductions | Ignored labels contribute zero (`contribution_false`), and the empty-reduction policy is a named definition, `mean`. |
| `AutogradDomain.lean` | Masking after undefined division | The reference expression shifts the denominator by epsilon before masking (`maskAfterSafeDiv_eq`). |
| `StableLoss.lean` | Numerically unstable losses and domain-sensitive operations | Logit losses use the stable log-softmax path, and the probability clamp computes $\log(1 - \varepsilon)$ as `log1p (-ε)` (`crossEntropy_probabilities`). |
| `Broadcasting.lean` | Missing axes and silent broadcasts | Dimension changes are explicit terms with shape evidence (`unstack_broadcast_row`). |

## Two Theorems in Detail

For hard-masked attention, every key past the mask's diagonal, `i + diagonal < j`, receives
exactly zero weight. With `diagonal = 0` that is every strict-future key, the usual causal mask:

```text
theorem TorchLean.Softmax.innermost_causalMask_eq_zero
    {nQ nK diagonal : Nat} (scores : TorchLean.Tensor ℝ [nQ, nK])
    (i : Fin nQ) (j : Fin nK) (hij : i.val + diagonal < j.val) :
    TorchLean.Tensor.get2 (TorchLean.Softmax.innermost scores
      (some (TorchLean.Attention.causalMask nQ nK diagonal))) i j = 0
```

Lean defines the core `Float32` operations through `Float32.Model`. FloatLib relates them to its
binary32 semantics, and its theorem gives addition agreement for finite operands:

```lean
import FloatLib.Floats.Formats.IEEE754
open FloatLib.Floats

example (a b : Float32) (ha : a.isFinite = true) (hb : b.isFinite = true) :
    (ExecFloat.Binary.ofFloat32 (a + b) : Binary32) =
      ExecFloat.Binary.ofFloat32 a + ExecFloat.Binary.ofFloat32 b :=
  ExecFloat.Binary.ofFloat32_add_of_isFinite a b ha hb
```

Signed zeros and subnormals count as finite inputs, and no premise requires the result to be
finite, so overflow is covered. A NaN or infinite input lies outside this theorem. Square root has
its own export theorem, which covers every configured input and canonicalizes NaNs at the native
boundary because Lean stores one NaN representation. These equalities are about Lean's model of
`Float32`. They don't certify compiled CPU instructions, CUDA kernels or a library's reduction
order.

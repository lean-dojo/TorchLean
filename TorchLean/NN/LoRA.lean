/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Operations

/-!
# Low-Rank Adapters

LoRA represents a linear-weight update as two smaller matrices. For a base weight
$W : \mathbb{R}^{d_{out}\times d_{in}}$, in the `[outputWidth, inputWidth]` layout of `nn.linear`
and `Tensor.linear`, an adapter of rank $r$ uses an input factor
$A : \mathbb{R}^{r\times d_{in}}$ and an output factor
$B : \mathbb{R}^{d_{out}\times r}$, the `lora_A` and `lora_B` weights of Hugging Face PEFT:

$$W_{eff}=W+(BA)s.$$

The paper's scale is $s = \alpha / r$. `Parameters` holds the two factors, `weightUpdate` and
`effectiveWeight` form $(BA)s$ and $W + (BA)s$, and `linear` maps each input row $x$ of a batch to
$W_{eff}x$, so the base layer's weight is passed in unchanged. Which parameters to train is up to
the training code.

The arithmetic is the same at every scalar type, commutative or not: entry $(o, i)$ of the update
is $(\sum_k B_{ok}A_{ki})s$, and output entry $o$ of a row $x$ is $\sum_i (W_{eff})_{oi}x_i$, each
sum a left fold from zero with the left factor on the left, the products of `Tensor.linear`.

Reference: Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models” (2021),
https://arxiv.org/abs/2106.09685.
-/

@[expose] public section

namespace TorchLean.LoRA

open TorchLean.Tensor

/-- LoRA factors for a linear weight of shape `outputWidth × inputWidth`. -/
structure Parameters (α : Type) [TorchLean.Storage α]
    (inputWidth rank outputWidth : Nat) where
  /-- The factor $A$, projecting the input dimension to the adapter rank (PEFT's `lora_A`). -/
  inputFactor : Tensor α [rank, inputWidth]
  /-- The factor $B$, projecting the adapter rank to the output dimension (PEFT's `lora_B`). -/
  outputFactor : Tensor α [outputWidth, rank]

/-- The scaled low-rank update $(BA)s$: entry $(o, i)$ is $(\sum_k B_{ok}A_{ki})s$. -/
def weightUpdate {α : Type} [TorchLean.Storage α] [Add α] [Mul α] [Zero α]
    {inputWidth rank outputWidth : Nat}
    (parameters : Parameters α inputWidth rank outputWidth) (scale : α) :
    Tensor α [outputWidth, inputWidth] :=
  Tensor.scale (Tensor.matmul parameters.outputFactor parameters.inputFactor) scale

/-- `effectiveWeight W p s` is the adapted weight $W + (BA)s$, where `p` holds $A$ and $B$. -/
def effectiveWeight {α : Type} [TorchLean.Storage α] [Add α] [Mul α] [Zero α]
    {inputWidth rank outputWidth : Nat}
    (baseWeight : Tensor α [outputWidth, inputWidth])
    (parameters : Parameters α inputWidth rank outputWidth) (scale : α) :
    Tensor α [outputWidth, inputWidth] :=
  Tensor.add baseWeight (weightUpdate parameters scale)

/--
`linear input W p s` applies the adapted weight $W + (BA)s$ to each row of `input`, for any leading
batch shape, with no bias. In PyTorch terms it is `F.linear(input, W + s * (B @ A))`, where `W` is
the weight of the `nn.linear` or `Tensor.linear` layer it adapts. The full
`outputWidth × inputWidth` weight is formed once and shared by all rows.
-/
def linear {α : Type} [TorchLean.Storage α] [Add α] [Mul α] [Zero α]
    {batchShape : Shape} {inputWidth rank outputWidth : Nat}
    (input : Tensor α (batchShape ++ [inputWidth]))
    (baseWeight : Tensor α [outputWidth, inputWidth])
    (parameters : Parameters α inputWidth rank outputWidth) (scale : α) :
    Tensor α (batchShape ++ [outputWidth]) :=
  let weight := effectiveWeight baseWeight parameters scale
  TorchLean.Tensor.mapLeading batchShape
    (fun row => Tensor.matmul weight row)
    input

end TorchLean.LoRA

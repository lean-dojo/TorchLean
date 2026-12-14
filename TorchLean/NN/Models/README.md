# `TorchLean/NN/Models`

The models, of two kinds. The spec models write a complete forward pass over the tensors and layer
specs of `TorchLean/Tensor` (`MLP.forward`, `Transformer.forward`, `T5.forward`, the diffusion
samplers, the classical baselines), with theorems about them. The architecture constructors
(`nn.cnn`, `nn.resnet`, `nn.vit`, `nn.unet`, `nn.bert` and the rest) build executable models
from the same typed layers, which the trainer runs on the CPU or GPU.

## An example

```lean
import TorchLean.NN.Models.CNN
import TorchLean.NN.Module
open TorchLean

-- LeNet-5 reads one 32 × 32 channel and gives ten logits.
def leNet : nn.Sequential [1, 32, 32] [10] :=
  nn.build 2026 (nn.cnn nn.CNN.Config.leNet5)

def main : IO Unit := do
  let module ← nn.Module.instantiate leNet (α := Float)
  module.eval
  let logits ← module.forward (Tensor.full [1, 32, 32] 0.5)
  IO.println (Tensor.pretty logits)
```

`nn.build` fixes the initialization seed and plan of every layer from the seed `2026`, and
`nn.Module.instantiate` draws the parameters from those plans into binary64 storage that a forward
pass reads.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the models. A file imports the model it uses, such as
`TorchLean.NN.Models.CNN`, and `Trainer.create` trains an architecture as in
[the NN layer's example](../README.md). The files, by family:

- Vision: `CNN.lean` (with `nn.CNN.Config.leNet5`, `alexNet` and `vgg`), `ResNet.lean`,
  `MobileNet.lean`, `DenseNet.lean`, `ViT.lean`, `UNet.lean`, `CLIP.lean`.
- Sequences: `Transformer.lean`, `T5.lean`, `BERT.lean`, `CausalTransformer.lean` (GPT and LLaMA
  configurations), `Mamba.lean`, `S4.lean`, `Recurrent.lean`, `Word2Vec.lean`. The trainable
  encoder-decoder Transformer is `nn.encoderDecoder` with `nn.transformerDecoder`
  (`TorchLean/NN/Builder/EncoderDecoder.lean`). Key-value cached decoding:
  `Transformer/Decode.lean` (every causal stack of encoder or decoder layers) and
  `CausalTransformer/Decode.lean` (`Decoder.decode` and `Decoder.generate` from a model's
  parameters).
- Graphs: `GCN.lean`, `GraphSAGE.lean`, `GAT.lean`. Each propagates along an edge list
  (`nn.Graph`, PyTorch Geometric's `edge_index`) with the message passing of
  `TorchLean/NN/Functional/Graph.lean` (`propagate`, `segmentSoftmax`, `scatterRows`), so no
  `[n, n]` tensor is built. `nn.Graph.ofAdjacency` gives the graph of a Boolean adjacency matrix.
- Generative: `Autoencoder.lean`, `VAE.lean`, `VQVAE.lean`, `GAN.lean`, `NormalizingFlow.lean`,
  `Diffusion.lean`, `Generative.lean`, `MaskedPatchReconstructor.lean`.
- Operators and dynamics: `FNO.lean`, `DeepONet.lean`, `KAN.lean`, `Hopfield.lean`.
- Classical: `LinearRegression.lean`, `LogisticRegression.lean`, `SVM.lean`, `PCA.lean`,
  `KMeans.lean`, `KNN.lean`, `NaiveBayes.lean`, `GMM.lean`, `HMM.lean`, `DecisionTree.lean`,
  `RandomForest.lean`, `GradientBoostedTrees.lean`, `Perceptron.lean`.
- Reinforcement learning: `PPO.lean`, `ContinuousControl.lean`.
- Heads: `Classifier.lean`.

A subdirectory with a model's name holds its parts and the proofs about it.

A model's training objective is best written with registered operators, so that the autograd
tape differentiates it, as the linear and logistic regressions and the SVMs do. A hand-written
backward comes with a theorem that ties it to the derivative, as `MLP.vjpOp` does
(`MLP.vjpOp_backward_eq_fderiv`).

## Documentation

[`TorchLeanExamples/Models`](../../../TorchLeanExamples/Models/README.md) trains these models from
the command line. The guide's pages [Modern Models][modern] and [Generative Models][generative]
cover several of them.

[modern]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Modern-Models/
[generative]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Generative-Models/

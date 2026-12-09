---
title: Examples
---

Each example below comes with its code and the commands to run it. Some are site pages and some
are chapters of the [guide]({{ '/blueprint/' | relative_url }}).

## Tensor programs and training

- [Custom Tensor Computations]({{ '/examples/custom-computations/' | relative_url }})
  Write a tensor function as an ordinary Lean function and run it on the CPU or a GPU, with
  conditionals, reductions, loops, structural recursion and folds over inductive types. With
  `custom_op`, one declaration of a scalar formula gives an operator, a layer and its gradient,
  plus a GPU kernel and a roundoff bound when the formula allows them.

- [Supervised Training]({{ '/blueprint/Machine-Learning-and-Training/Training/' | relative_url }})
  Build a model, load its training data from a CSV file and train it in Lean, reporting the loss
  as training proceeds.

- [Autograd Basics]({{ '/blueprint/Automatic-Differentiation/Differentiation/' | relative_url }})
  Compute gradients of small tensor functions and inspect the recorded operations and their local
  derivative rules.

- [Graph IR and Bounds]({{ '/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/' | relative_url }})
  Lower a small model to the graph IR, then use the graph for shape checks, execution traces and
  interval bounds.

## Models

- [GPT-Style Text]({{ '/examples/text-models/#gpt-2' | relative_url }})
  Tokenize bytes, build next-token examples, train a small causal transformer, save a checkpoint
  and sample continuations. The same page trains a Mamba state-space model.

- [Diffusion]({{ '/examples/diffusion/' | relative_url }})
  Train a small denoiser, run deterministic DDIM sampling and inspect the generated images and the
  saved loss log.

- [Scientific ML]({{ '/examples/scientific-ml/' | relative_url }})
  Train a Fourier neural operator on Burgers data or a PINN from its equation, with separate checks
  for PDE residuals and datasets.

- [Reinforcement Learning]({{ '/blueprint/Modern-Architectures-and-Applications/Reinforcement-Learning/' | relative_url }})
  Run PPO on Lean-native and Gymnasium environments and inspect the rollout, reward and policy
  artifacts that enter training.

## PyTorch, JAX and StableHLO

- [Checking a Captured Computation]({{ '/examples/verify/' | relative_url }})
  Call `torchlean.verify` on a PyTorch or JAX function or a StableHLO module. It checks the
  captured graph's types and shapes, runs the IR's CPU reference on given arguments and compares
  its outputs bit for bit with a reference output for those arguments.

- [JAX Computations and Lean Proofs]({{ '/examples/jaxpr/' | relative_url }})
  Import a JAX function into the graph IR, compare its outputs and prove that the sum of squares
  it computes is invariant under every permutation of its input. StableHLO modules from JAX,
  TensorFlow and PyTorch are imported into the same IR.

- [PyTorch Round Trip]({{ '/blueprint/PyTorch-JAX-and-StableHLO/PyTorch-and-JAX-Interoperability/' | relative_url }})
  Export PyTorch weights, load them into a TorchLean model and check that their shapes match.

## Floating point and numerical analysis

- [Floating-Point Formats and Proofs]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
  Choose a floating-point format with FloatLib, compare rounded computations and prove their
  numerical properties.

- [Numerical Runtime Certificates]({{ '/examples/numerical-runtime/' | relative_url }})
  Compute intervals for a small MLP and replay its binary32 computation, checking every
  intermediate result. Prove a roundoff bound for a function of your own, specify the reduction
  order of a sum, and recover the order that PyTorch, cuBLAS and NumPy use.

## Verification and bugs

- [IBP and CROWN Verification]({{ '/examples/verification/' | relative_url }})
  Bound a model's outputs over an input region with IBP or CROWN, and check certificates exported
  by other verification tools.

- [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }})
  Common ML bugs stated as small Lean specifications: causal masks, KV caches, token ids,
  normalization state, batching, Float32 behavior and formulas that fail under rounding.

- [3D Vision Certificates]({{ '/examples/3d-vision/' | relative_url }})
  Export camera and box tensors from a detector, recompute the projection in Lean and reject boxes
  that do not enclose the projected corners.

If you run one of these on a model of your own, or would like to see a computation covered here,
please [open an issue](https://github.com/lean-dojo/TorchLean/issues).

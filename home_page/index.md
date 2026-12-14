---
# layout: home
description: "Tensor programming, machine learning and scientific computing in Lean 4, with proofs."
---

<section class="home-intro">
  <div class="home-intro-copy">
    <p>
      TorchLean is an open-source framework for tensor programming, machine learning and
      scientific computing in Lean 4. We're interested in developing mathematical specifications,
      executable implementations and formal proofs of ML algorithms within the same framework.
      This includes everything from tensor algebra and automatic differentiation to numerical
      analysis, model verification and GPU execution.
    </p>
  </div>

  <figure class="home-overview">
    <video
      src="{{ '/assets/media/figures/torchlean-overview.mp4' | relative_url }}"
      poster="{{ '/assets/media/figures/torchlean-overview.jpg' | relative_url }}"
      aria-label="Features of TorchLean: a model in Lean, a shape error caught before the model runs, its training speed next to PyTorch and JAX, the GPUs it runs on, the shared IR and StableHLO import, floating-point bounds, your own operators, and the theorems behind them."
      controls muted playsinline preload="metadata"></video>
    <figcaption>Figure 1. Features of TorchLean.</figcaption>
  </figure>

</section>

<section class="home-highlights" markdown="1">

## Features

- **Tensor Programming** `Tensor α s` stores the entries of a tensor of shape `s : Shape` in one
  row-major buffer chosen by the `Storage α` typeclass, and its field `size_eq` states that the
  buffer has exactly one entry for every coordinate of the shape. Since the shape is part of the
  type, shape constraints are part of the types of tensor operations and are checked during
  elaboration. Indexing, broadcasting, reshaping and linear algebra are generic in the scalar
  type, and the
  [tensor library]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
  works on its own, without any neural network.
- **Machine Learning** Models are built from layers composed with `nn.Sequential![...]`, and
  training updates them with SGD, Adam, AdamW, Muon, SOAP and other optimizers written as pure
  functions on tensors. On a GPU, every optimizer's update runs on the device. The library
  includes MLPs, CNNs, ResNets, transformers such as BERT, T5 and ViT, encoder-decoder
  Transformers, VAEs, GANs, diffusion models, graph networks over edge lists (GCN, GraphSAGE and
  GAT), Fourier neural operators and DeepONets, classical
  models such as decision trees, SVMs and Gaussian mixtures, and
  [reinforcement learning]({{ '/blueprint/Modern-Architectures-and-Applications/Reinforcement-Learning/' | relative_url }})
  with MDPs, bandits, DQN and PPO. See
  [training]({{ '/blueprint/Machine-Learning-and-Training/' | relative_url }}) and
  [modern models]({{ '/blueprint/Modern-Architectures-and-Applications/Modern-Models/' | relative_url }}).
- **Automatic Differentiation** For $$f : \mathbb{R}^n \to \mathbb{R}^m$$, the JVP is
  $$Df(x)\,v$$ and the VJP is $$Df(x)^\top w$$. TorchLean computes both, along with `grad`,
  `jacrev`, `jacfwd`, `hessian`, `hvp`, and input-directional derivatives of any order through
  nested dual numbers. A loss can also contain input derivatives of a model
  (`autograd.Model.jetRef`), computed by a forward-mode interpreter over the operators of the
  session that runs the loss, so a physics-informed loss trains on the GPU.
  Over the reals, `TypedGraph.vjpChecked_eq_fderiv` and `TypedGraph.jvpChecked_eq_fderiv` identify
  the passes of a checked graph, with derivative certificates at its nodes, with Mathlib's Fréchet
  derivative, and `tangent_backprop_eq_fderiv` identifies nested-dual execution of the reverse pass
  with its higher derivatives. The stored gradients of the built-in operators are proved to be the
  adjoints of their Fréchet derivatives at the points their hypotheses name, except a gradient that
  is a chosen surrogate such as the straight-through estimator, and the `op_deriv` tactic proves
  the same of a backward pass you write. See the
  [autograd proofs]({{ '/blueprint/Automatic-Differentiation/Autograd-Proofs/' | relative_url }}).
- **Intermediate Representation** Operators are the constructors of `TorchLean.Op`, indexed by
  their typed input and output ports, and the IR is a graph of them. `Graph.check` accepts exactly
  the well-formed graphs (`Graph.check_ok_iff`), models lower into the IR with `IR.lowerForward`,
  and the autograd tape records the same operators through the same rules. Typed programs add
  casts, calls and structured control flow on top of graphs. Transformations such as
  `IR.Graph.withLeftFold` come with theorems: over ℝ, a graph that evaluates gives the same outputs
  with every reduction set to the left fold (`IR.Graph.eval_withLeftFold_real`). See
  [operator semantics]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/' | relative_url }})
  and the [IR]({{ '/blueprint/Intermediate-Representations-and-Compilers/' | relative_url }}).
- **Framework Interoperability** Models don't have to be rewritten in Lean. Computations from
  PyTorch (torch.export or FX, with ATen's backward operators), JAX (Jaxprs) and StableHLO modules,
  as text or bytecode, which JAX, TensorFlow and PyTorch through torch_xla all write, come into the
  same IR, and so does the static part of ONNX models. An imported computation is type-checked, runs
  on TorchLean's backends, can be compared bit for bit with the framework's own outputs, and is a
  Lean object that the theorems about graphs and programs apply to. Safetensors files are read and
  written in Lean, and name maps load the Hugging Face (PyTorch and Flax) checkpoints of GPT-2,
  BERT and LLaMA and the MLX checkpoints of GPT-2 and LLaMA into TorchLean models. `@torchlean.compile` on a PyTorch module or a PyTorch
  or JAX function checks the captured graph while PyTorch or JAX still executes it, and
  `PyTorch.emit` writes an IR graph back out as a PyTorch module. Each importer covers a stated
  fragment of its framework and refuses an operation it can't map by name. See
  [checking a captured computation]({{ '/examples/verify/' | relative_url }}),
  [importing StableHLO]({{ '/examples/jaxpr/#importing-stablehlo' | relative_url }}) and
  [PyTorch, JAX and StableHLO]({{ '/blueprint/PyTorch-JAX-and-StableHLO/' | relative_url }}).
- **Numerical Analysis** Through [FloatLib](https://lean-dojo.github.io/FloatLib/), the scalar
  type can be any IEEE binary format, with executable arithmetic and proofs about rounding. For a
  function written once over any scalar, `roundoff` proves its error bound in every IEEE format,
  and `#roundoff_check` puts that bound next to the actual error at chosen inputs. Since
  floating-point addition isn't associative, every ordered operation takes an explicit reduction
  order: a left fold, a pairwise tree, blocks, strided lanes or any composition of them, each with
  its coverage and depth proved, so the ordered-sum error bound applies to it. `TorchLean.Reveal`
  recovers the order a native sum uses from its outputs, with a proof that it returns the right
  tree for any function that adds along a binary tree: on an A100, the outputs of one binary32
  entry of a cuBLAS matrix product with 1,024 terms fit a tree of depth 36. See
  [floating-point semantics]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
  and the [numerical runtime example]({{ '/examples/numerical-runtime/' | relative_url }}).
- **GPU Execution** The GPU backend is built on LibTorch and runs on NVIDIA GPUs and, with a ROCm
  build of torch, on AMD GPUs. ATen evaluates the model operators, kernels generated from Lean
  definitions are compiled by NVRTC or hipRTC, and TorchLean keeps its own differentiation tape,
  choosing the backward operations and managing the saved tensors. A structurally recursive
  function over an inductive type becomes, through `Fold.of`, a fold that runs level by level on
  the GPU, with a proof that the fold computes the function on every tree of fewer than $$2^{64}$$
  nodes. We test with five CUDA toolkits from 12.6 to 13.5 on an A100, and 36 of the 37 GPU
  checks we ran on an AMD Instinct MI355X pass.
  A proof about a generated kernel covers its expression, not the GPU compiler, the driver or the
  hardware.
  See [GPUs]({{ '/cuda/' | relative_url }}) and the
  [installation guide]({{ '/installation/' | relative_url }}).
- **Custom Operators** `custom_op` declares an operator from its formula on one scalar. From that
  declaration we get the formula at every scalar type, a layer with its gradient on the autograd
  tape (for one or two arguments), an IR operator, a GPU kernel with a proof that it computes the
  formula (when the formula uses only arithmetic, `fma`, comparisons and `if`) and, with one more
  import, its roundoff bound. Derivative rules can also be given explicitly.
  [Define your own operator]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
  walks through it.
- **Neural Network Verification** Given a network $$f_\theta$$, an input region $$\mathcal{X}$$
  and a property $$P$$, we want $$\forall x \in \mathcal{X},\ P(f_\theta(x))$$. TorchLean
  implements interval bound propagation (IBP) and CROWN over graphs of registered operators, with
  soundness theorems. A query written outside Lean is checked by recomputing its CROWN bounds in
  exact rational arithmetic, and `Certificate.CROWNQuery.isTextAccepted_sound` proves that an
  accepted query's inequalities hold for every real input in its box. See
  [verification]({{ '/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/' | relative_url }}).
- **Mathematical Foundations** The same definitions support mathematics about models. We have
  formalized universal approximation of Lipschitz functions on a compact interval by
  one-hidden-layer ReLU networks, linear convergence of gradient descent with a small enough step
  on strongly convex objectives with a Lipschitz gradient, algorithmic stability, differential
  privacy, self-supervised objectives, and Cholesky and QR factorizations. See
  [mathematical foundations]({{ '/blueprint/Mathematical-Foundations-of-Machine-Learning/' | relative_url }}).

</section>

<section class="home-research" markdown="1">

## Research questions

Much of the mathematical analysis of neural networks assumes exact real arithmetic and a particular
formulation of the algorithm, while implementations involve finite-precision arithmetic, compiler
transformations, approximate operators and hardware-specific kernels. Understanding the
relationship between these implementations and their mathematical specifications is an important
problem in verified machine learning, and it raises the questions we're most interested in:

- How do we reason about the implementation of an ML algorithm rather than only its mathematical
  formulation?
- How do we establish correspondence between specifications, intermediate representations and
  executable implementations?
- How do rounding, precision and kernel implementation affect training and inference?
- Can formal verification help identify bugs or guide the development of more reliable ML
  software?
- How can we use Lean to explore mathematical properties of modern ML architectures?

We have also found bugs across major libraries such as NVIDIA's, PyTorch, AWS, tinygrad, JAX and
Python itself.

I also write longer experiments and proofs with TorchLean on my blog,
[TorchLean Verified Examples](https://robertboy18.github.io/TorchLean-Verified-Examples/), if you
want to try more :)

</section>

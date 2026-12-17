---
# layout: home
description: "Tensor programming, machine learning and scientific computing in Lean 4, with proofs."
---

<section class="home-intro">
  <div class="home-intro-copy">
    <p>
      TorchLean is an open-source framework for tensor programming, machine learning and
      scientific computing in Lean 4. We're interested in writing ML algorithms in Lean,
      running them on CPUs and GPUs and proving properties about the same definitions.
    </p>
    <p>
      We've also been working on bringing models written in other frameworks into Lean.
      We now support computations from PyTorch and JAX, as well as StableHLO and ONNX,
      through a common intermediate representation.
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

- **Tensor Programming** In `Tensor α s`, `α` is the type of each entry and `s` is the shape.
  For example, `Tensor Float [4, 2]` is a matrix with four rows and two columns. Since the shape
  is part of the type, Lean checks the dimensions when we compose operations. We store the entries
  in a row-major buffer chosen by `Storage α`, with a proof (`size_eq`) that there's exactly one
  entry per coordinate. Indexing, broadcasting, reshaping and linear algebra are generic in the scalar
  type, and the
  [tensor library]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
  works on its own, without any neural network.
- **Machine Learning** We compose layers with `nn.Sequential![...]` and train the resulting model
  with SGD, Adam, AdamW, Muon, SOAP or any of the other optimizers we've implemented as pure
  functions on tensors, or with L-BFGS. On a GPU, every optimizer's update runs on the device. The
  library includes MLPs, CNNs, ResNets, transformers such as BERT, T5 and ViT, encoder-decoder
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
  For a checked graph with derivative certificates at each node, we've proved that the two
  passes agree with the Fréchet derivative in Mathlib and its adjoint over the reals
  (`TypedGraph.jvpChecked_eq_fderiv` and `TypedGraph.vjpChecked_eq_fderiv`). We also prove that
  running the reverse pass with nested dual numbers gives the corresponding higher derivatives
  (`tangent_backprop_eq_fderiv`). For built-in operators we prove the adjoint formula wherever the
  hypotheses of the derivative rule hold. We specify surrogate gradients such as the
  straight-through estimator separately. You can use `op_deriv` for your own backward pass. See the
  [autograd proofs]({{ '/blueprint/Automatic-Differentiation/Autograd-Proofs/' | relative_url }}).
- **Intermediate Representation** We represent a computation as a graph of operations. Each
  constructor of `TorchLean.Op` specifies the types of its inputs and outputs. `Graph.check` accepts exactly
  the well-formed graphs (`Graph.check_ok_iff`), models lower into the IR with `IR.lowerForward`,
  and the autograd tape records the same operators through the same rules. Typed programs add
  casts, calls and structured control flow on top of graphs. Transformations such as
  `IR.Graph.withLeftFold` come with theorems: over ℝ, a graph that evaluates gives the same outputs
  with every reduction set to the left fold (`IR.Graph.eval_withLeftFold_real`). See
  [operator semantics]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/' | relative_url }})
  and the [IR]({{ '/blueprint/Intermediate-Representations-and-Compilers/' | relative_url }}).
- **Framework Interoperability** You can import a PyTorch model through `torch.export` or FX
  (including supported ATen backward operators) and a JAX function through its Jaxpr. We also
  import StableHLO modules as text or bytecode from JAX, TensorFlow and PyTorch through
  `torch_xla`, as well as the static subset of ONNX. Once we have the graph, we can type-check
  it, run it in TorchLean, compare the outputs bit for bit with the original framework on the
  same inputs and apply our theorems about graphs and programs. Safetensors files are read and
  written in Lean, and name maps load the Hugging Face (PyTorch and Flax) checkpoints of GPT-2,
  BERT and LLaMA and the MLX checkpoints of GPT-2 and LLaMA into TorchLean models. `@torchlean.compile` on a PyTorch module or a PyTorch
  or JAX function checks the captured graph while PyTorch or JAX still executes it, and
  `PyTorch.emit` writes an IR graph back out as a PyTorch module. Each importer reports unsupported operations by name. See
  [checking a captured computation]({{ '/examples/verify/' | relative_url }}),
  [importing StableHLO]({{ '/examples/jaxpr/#importing-stablehlo' | relative_url }}) and
  [PyTorch, JAX and StableHLO]({{ '/blueprint/PyTorch-JAX-and-StableHLO/' | relative_url }}).
- **Numerical Analysis** We use [FloatLib](https://lean-dojo.github.io/FloatLib/) to run computations
  in any IEEE binary format and prove bounds on rounding errors. For a function written once over
  any scalar from the operations it supports, `roundoff` proves an error bound in every IEEE
  format for finite inputs and no overflow,
  and `#roundoff_check` puts that bound next to the actual error at chosen inputs. We make the reduction order explicit since floating-point addition isn't associative.
  We support left folds, pairwise trees, blocks, strided lanes and compositions of these.
  For each we prove coverage and depth bounds so we can apply the error bound for ordered sums.
  We've also proved that `TorchLean.Reveal` recovers the reduction tree from the outputs of
  a sum when the implementation adds along a binary tree. On an A100, for example, the results
  we measured for one binary32 entry of a cuBLAS matrix product with 1,024 terms were consistent
  with a tree of depth 36. See
  [floating-point semantics]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
  and the [numerical runtime example]({{ '/examples/numerical-runtime/' | relative_url }}).
- **GPU Execution** We use LibTorch with CUDA on NVIDIA GPUs and ROCm on AMD GPUs. ATen evaluates
  the model operators and we compile kernels generated from Lean with NVRTC or hipRTC.
  TorchLean keeps its own differentiation tape, chooses the backward operations and manages
  the saved tensors. A structurally recursive
  function over an inductive type becomes, through `Fold.of`, a fold that runs level by level on
  the GPU, with a proof that the fold computes the function on every tree of fewer than $$2^{64}$$
  nodes. We test with five CUDA toolkits from 12.6 to 13.5 on an A100, and 36 of the 37 GPU
  checks we ran on an AMD Instinct MI355X pass.
  Our proofs cover the generated kernel expressions. We still rely on the GPU compiler,
  driver and hardware to execute them correctly.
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
- **Mathematical Foundations** We've also used these definitions to formalize universal approximation of Lipschitz functions on a compact interval by
  one-hidden-layer ReLU networks, linear convergence of gradient descent with a small enough step
  on strongly convex objectives with a Lipschitz gradient, algorithmic stability, differential
  privacy, self-supervised objectives, and Cholesky and QR factorizations. See
  [mathematical foundations]({{ '/blueprint/Mathematical-Foundations-of-Machine-Learning/' | relative_url }}).

</section>

<section class="home-research" markdown="1">

## Research questions

A lot of the mathematics we use in ML assumes exact real arithmetic. In practice we train
models in mixed precision, apply compiler optimizations and run different kernels depending on
the hardware. Much of our work on TorchLean has been motivated by trying to understand how
these choices affect the algorithms we implement.

- How do we reason about the implementation of an ML algorithm rather than only its mathematical
  formulation?
- How do we establish correspondence between specifications, intermediate representations and
  executable implementations?
- How do rounding, precision and kernel implementation affect training and inference?
- Can formal verification help identify bugs or guide the development of more reliable ML
  software?
- How can we use Lean to explore mathematical properties of modern ML architectures?

Along the way we've found bugs in PyTorch, JAX, tinygrad, Python and libraries from NVIDIA
and AWS. We've collected examples and Lean proofs in the [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }}).

I also write about some of the experiments and proofs in more detail on my blog,
[TorchLean Verified Examples](https://robertboy18.github.io/TorchLean-Verified-Examples/), if you
want to try more :)

</section>

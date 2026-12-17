---
title: Updates
---

<nav class="timeline-nav" aria-label="TorchLean update timeline">
  <a href="#december-2026-lean-437">Lean 4.37, L-BFGS and training recipes</a>
  <a href="#december-2026-training">Training on the device, ONNX and safetensors</a>
  <a href="#december-2026-release">AMD GPUs and StableHLO</a>
  <a href="#november-2026-lean-436">Lean 4.36 and Python graph import</a>
  <a href="#november-2026-proved-gradients">Proved gradients and trees</a>
  <a href="#november-2026-operator-table">One operator table</a>
  <a href="#october-2026-one-tape">One tape and MoE</a>
  <a href="#october-2026-lean-435">Lean 4.35 and numerical fixes</a>
  <a href="#october-2026-custom-computations">Custom computations</a>
  <a href="#september-2026-libtorch">LibTorch backend</a>
  <a href="#september-2026-floatlib">FloatLib and precision</a>
</nav>

<div class="updates-timeline">

<article class="update-card" id="december-2026-lean-437" markdown="1">
  <div class="update-date">December 2026</div>
  <div class="update-body" markdown="1">

## Lean 4.37, L-BFGS and Training Recipes

TorchLean moves to Lean 4.37 and Mathlib v4.37.0, with FloatLib on Lean 4.37 as well. No theorem
statement changed. The update repairs proofs for Mathlib's renames and for how Lean 4.37 shows a
`let` after unfolding, and the guide and the API documentation are rebuilt on the new toolchain.

We've also added L-BFGS, the quasi-Newton method of `torch.optim.LBFGS`, with the same options,
defaults and strong Wolfe line search. It takes the objective as a closure, since one step
evaluates it several times, and it runs on every model and scalar, on the CPU and on CUDA. The
optimizers, schedules and losses that published training recipes ask for are in the library now,
and so are the benchmark programs of the TorchLean paper.

- **The step.** `optim.LBFGS.step` is one call of torch's `step(closure)`, written operation by
  operation from PyTorch 2.13's code: the history of `historySize` pairs, the two-loop recursion,
  the first step length, the stopping tests and, with `lineSearch? := some .torch`, the bracketing
  and zoom of `_strong_wolfe`. It works on any carrier of flat parameter vectors
  (`optim.LBFGS.Space`), host tensors or device buffers. On Rosenbrock's function in binary64, with
  both closures written in the same operations, eight steps give torch's losses and parameters word
  for word, with and without the line search.
- **On objective modules.** `module.lbfgs config` binds L-BFGS to the trainable parameters of any
  objective module, laid out as torch lays out its flat parameters. On CUDA the parameters and the
  history stay on the device: each evaluation is one batch step whose gradients the step hands
  over on the device (`ScalarTrainer.Update.device`), and a step reads back only the losses and the
  scalars of its dot products and norms, the values torch reads too. Adam and then L-BFGS on one
  module, the recipe of Raissi et al.'s physics-informed networks, works too. On a least-squares
  MLP, with and without the line search and after Adam, the steps make torch's evaluation and
  iteration counts, and the iterates stay within 4.4 times the distance from torch's run of
  torch's own runs from a start one ulp away, for as long as those stay within a relative 10⁻⁵, on
  the CPU and on CUDA.
  [Optimizers](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/Optimizer/README.md)
- **Weight decay, schedules and label smoothing.** SGD and Adam take torch's coupled
  `weight_decay` (`optim.SGD.Options.weightDecay`, `optim.Adam.Options.coupledWeightDecay`): each
  step reads the gradient `g + p λ`, on the host, in the entrywise device rules and in Adam's
  device step, which forms the sum on the GPU, so a GAT trained with Adam's decay no longer updates
  on the host. `Trainer.Schedule.multiStep` is `MultiStepLR`, and `Loss.smoothedTarget` is the
  target of `label_smoothing`. Against torch over 20 steps, SGD, SGD with momentum and Adam with
  decay stay within 8.5 × 2⁻⁵² (relative); the gap is torch's fused multiply-add in `g + p λ`,
  which TorchLean rounds twice.
- **Recipes and replays from the command line.** `CLI.Training.RecipeOptions` builds a recipe's
  optimizer, schedule (multi-step, or linear warm-up then cosine) and smoothed targets from flags,
  and `CLI.Training.ReplayOptions` saves the state before the first update, reads the minibatches
  from a file of sample indices and opens a `Trainer.StepLog`, which writes each update's loss with
  its binary64 bits (or, for an update without one loss, its time), so another framework can replay
  a run from the same start and batches.
- **Off-policy RL from random starts.** `RL.OffPolicy.train` restarts each episode from a reset
  function and evaluates from given starts, and `OffPolicy.Agent.saveState` saves an agent's
  parameters. An agent that can't save now raises an error instead of doing nothing.
- **Faster forward mode on the GPU.** The constants of the forward-mode rules are scalars broadcast
  to their shape, and the checked `mulDiv` of binary32 and binary64 is one kernel instead of about
  35. A physics-informed network that differentiates its 8 × 20 tanh layers in forward mode at
  10,456 points (Raissi et al.'s Burgers equation, binary64, A100) takes 31 ms an Adam step
  instead of 322 ms, and 100 L-BFGS iterations take 3.8 s instead of 27.1 s, against 2.5 s for
  PyTorch, with every loss unchanged to the bit.
- **The paper's benchmarks.** The `bench_*` commands of `TorchLeanExamples` train the 19
  benchmarks of the TorchLean paper's evaluation and time its training steps; the examples README
  lists them with their recipes, and `scripts/datasets` downloads their data and writes the
  minibatch orders the paper's runs used.
  [Examples](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/README.md#benchmarks)

  </div>
</article>

<article class="update-card" id="december-2026-training" markdown="1">
  <div class="update-date">December 2026</div>
  <div class="update-body" markdown="1">

## Training on the Device, ONNX and Safetensors

We now keep tensors on the GPU throughout a training step and process whole minibatches there.
We've also added support for safetensors checkpoints, training ONNX models as layers,
encoder-decoder Transformers, cached decoding, DeepONets and Boolean outputs on the tape. TorchLean now uses FloatLib 4.5.0 on Lean 4.36.

- **Optimizers on the device.** Every optimizer of `optim.Algorithm` now updates its parameters
  and state on the GPU, including SGD with momentum, AdaGrad, RMSProp and Adadelta, which ran on
  host tensors. These four and plain SGD are each written once as an entrywise rule
  (`optim.Lanes.Rule`), whose host update is the same step, and one device step runs any such rule
  over flat batches of the parameters. Target networks of the RL agents move by Polyak averaging
  through the same runner (`ParamList.update`, `optim.Polyak.rule`).
  [Training on the device]({{ '/cuda/#training-on-the-device' | relative_url }})
- **Range guards on the device.** The guards of attention, the scaled batched product and
  `mul_div` compute their flags on the device and recompute a flagged entry there, as its exact
  value rounded once. The host no longer synchronizes for them, and no flagged matrix is replayed
  on the host.
- **Buffers, index data and constants.** Batch normalization updates its running statistics with
  the session's operators, on the device and inside replayed steps. A channel whose sum or squares
  overflow while its mean or variance does not gets them from the channel divided by its largest
  magnitude, in one kernel per update on the device. Gathers, scatters and embeddings form their
  positions on the device, except a binary16 or bfloat16 scatter-add with deterministic
  algorithms, which forms them on the host and doesn't replay. Class-index targets and token ids
  are replayable, and masks and constants go through a device cache. A native pullback computes no
  gradient for an input that needs none, except those of batch normalization, attention's values
  and the scatter extrema, which compute their gradients together.
- **Copies between devices.** `Buffer.toDevice` waits only for the work already queued on its
  buffer's device, and the later work of both devices waits for the copy. Before, it was ATen's
  copy, which also makes the source's device wait for everything queued on the target: with 200 ms
  of matrix products queued on the target, the source's next operation returned after 167 ms, and
  now after 0.7 to 1.4 ms.
  [GPU execution]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/' | relative_url }})
- **Gates in one kernel.** On CUDA, sigmoid's value and the sigmoid and tanh pullbacks are one
  kernel each in binary32 and binary64, with the same words as before. At batch 32, 32 time steps
  and width 128 in binary32, a GRU training step launches 3,012 kernels instead of 8,612 and takes
  143 ms instead of 196 ms, and an LSTM step 2,169 kernels instead of 8,953 and 72 ms instead of
  167 ms.
- **Deterministic reductions in one kernel.** With deterministic algorithms, the sum of a whole
  buffer runs one kernel for each pass of the tree of `LibTorch.reduceSumTree`, where it ran ten
  or more ATen kernels a pass, and keeps its bits. On an A100 it takes 0.05 ms for 2^20 binary32
  entries (0.86 ms before) and 0.30 ms for 2^26 (1.10 ms before, 0.21 ms for ATen's sum without
  deterministic algorithms). The largest entry of each row, which softmax subtracts, takes 0.29 ms
  for 65,536 rows of 1,024 entries (1.09 ms before) and counts `+0` above `-0`, so it's the same
  word in any order. In binary16 and bfloat16 the ordered column sums are one launch, where they
  made one ATen addition per row.
  [Determinism]({{ '/cuda/#determinism' | relative_url }})
- **Real minibatches.** RNN, GRU and LSTM layers run each time step over the whole minibatch, and
  so do ViT's class token, the U-Net, KAN, the FNO and the transposed convolution on CUDA. In the
  runner commands `--batch-size N` is now the model's batch axis and `--accumulate N` averages `N`
  minibatches into one update (it was `--batch-size` before). A command whose model has a fixed
  batch refuses another `--batch-size`.
  [Command-line reference]({{ '/blueprint/Modern-Architectures-and-Applications/Command-Line-Reference/' | relative_url }})
- **Derivatives inside a loss.** `autograd.Model.jetRef` and `Dual.coefficients` compute input
  derivatives of a model or program with the operators of the interpreter that runs the loss, by
  forward mode over each operator's tangent rule. On a CUDA session the derivatives are device
  tensors on the tape, and the reverse sweep differentiates the loss built from them, so the PINN
  example trains on the GPU through `nn.ObjectiveModule`.
  [Derivatives inside a loss](https://github.com/lean-dojo/TorchLean/blob/main/docs/AUTOGRAD.md#derivatives-inside-a-loss-on-any-device)
- **Graph layers on edge lists.** `nn.Graph n` is an edge list, as PyTorch Geometric's
  `edge_index`, and `nn.functional.propagate` and `segmentSoftmax` are the message passing every
  graph layer uses: GCN, GAT and the new GraphSAGE (`nn.sageConv`, `nn.graphSAGE`). No `[n, n]`
  tensor is built, and scatter maxima and minima run on the device. `nn.gat` and `nn.gatConv` now
  take a graph instead of a Boolean adjacency matrix.
- **Token models in the trainer.** `Trainer.create` takes models whose input is a tensor of token
  ids (`nn.IndexedModel`), on every trainer path, and `Data.fromIndexStream` builds their datasets.
  The language-model examples and Mamba train on token ids, and the one-hot routes are gone.
- **New models.** `nn.encoderDecoder` and `nn.transformerDecoder` build trainable encoder-decoder
  Transformers with every option of the encoder layer. Key-value caches
  (`MultiheadAttention.step`) decode every causal stack and encoder-decoder decoder, and
  `nn.CausalTransformer.Decoder.generate` decodes a trained language model greedily.
  `Attention.scaledDotProductAttention_step` proves that cached attention gives the rows of the
  full causal attention. `nn.deepONet` is a DeepONet over any branch and trunk networks.
  [DeepONet]({{ '/examples/scientific-ml/#deeponet' | relative_url }})
- **Boolean outputs on the tape.** Every index, Boolean and integer output of an operator is now a
  node of both tapes ([issue #57](https://github.com/lean-dojo/TorchLean/issues/57)), so the mask
  of a comparison such as `S < 1` reaches the next operator as a recorded value, and attention
  masks are inputs of the tape. The eager CPU tape is `Tape (Tape.Value α)`.
- **ONNX models as layers.** `torchlean.onnx` now reads each ONNX operator as the `jax.lax` calls
  of its schema and lowers the trace with the Jaxpr importer, folding shape computations at import.
  An imported model of one value input and one value output is a layer whose initializers are its
  trainable state, so it trains with `Trainer.create` on the CPU and on CUDA. A model with `erf`,
  the exact GELU of BERT and ViT, runs but can't be a layer yet. Each of the 13 measured exports of torchvision, Hugging Face, PaddlePaddle and Keras models
  imports with no operator refused and runs on CUDA. Over 100 updates the binary32 losses of an
  imported ResNet-18 drift from PyTorch's by up to 0.059, which we haven't traced.
  [ONNX import](https://github.com/lean-dojo/TorchLean/blob/main/docs/ONNX.md)
- **Safetensors.** Safetensors files are read and written in Lean, bit for bit, with exact
  conversions between dtypes. Name maps, written as data, load PyTorch state dictionaries, the
  Hugging Face and Flax checkpoints of GPT-2, BERT and LLaMA and the MLX checkpoints of GPT-2 and
  LLaMA into TorchLean models.
  [Safetensors](https://github.com/lean-dojo/TorchLean/blob/main/docs/SAFETENSORS.md)
- **CROWN through ReLU.** The backward CROWN pass relaxes each ReLU by CROWN's lines, the chord
  above and the line of adaptive slope below, where it kept the ReLU's interval box. On ReLU MLPs
  with 16 inputs, widths 8 to 256 and depths 1 to 16 at ε = 0.01, the summed output widths of full
  CROWN (`Op.crownBoxes`) match a NumPy CROWN's to six decimal places, and at width 32 and depth 2
  the sum is 12 times smaller than interval propagation's. At depth 32 the box is still sound but
  1,700 times wider than NumPy's, which we haven't traced. `Op.outputBoxCROWN?` and the `crown`
  algorithm of `trained.verify` run the same rule from interval boxes. `CROWN.Op.reluTerm_sound`
  proves the rule, and the enclosure theorems of a real run keep their statements. At a supplied
  point of the graph, `CROWN.Op.ProductEquation` now also asks each ReLU node for `max · 0` of its
  input.
  [CROWN](https://github.com/lean-dojo/TorchLean/blob/main/docs/CROWN.md)
- **Deep CROWN queries.** `verify crown-query` rounds each chord slope down to a multiple of
  2⁻⁶⁴, so the bit length of the bounds grows linearly with the depth instead of geometrically. A
  chain of five hidden ReLU layers of width 16 is checked in 0.24 s instead of 31 s, and one of
  eight in 0.43 s. `"slope_bits": null` keeps the slopes exact.
- **Long recorded graphs.** The IR recorder keeps the ports of its typed graph (`IR.OpGraph`) as
  a snoc list, one cell per value, and reads them by position from an array, where every step
  copied the list of all ports before it. Recording a chain of 32,000 `tanh` operators takes
  0.02 s and 95 MiB instead of 27 s and 15.4 GiB. `RecordState.ports` is now a `SnocList Port`:
  its list is `ports.toList`, and `portArray` holds the same ports as an array.
  [The recorded typed graph](https://github.com/lean-dojo/TorchLean/blob/main/docs/IR.md#the-recorded-typed-graph)
- **Long typed graphs.** The typed graph of `autograd` keeps the shapes of its nodes as a snoc
  list, one cell per node, and reads its contexts through arrays, where every node held a copy of
  the shapes before it. `autograd.grad` of a chain of 32,000 `tanh` operators on 16 entries takes
  0.52 s and 161 MiB instead of 35 s and 15.5 GiB, and a hand-written chain of 64 squaring nodes
  elaborates in about 50,000 heartbeats, where one of 16 ran out of Lean's default budget. Typed
  graphs are indexed by `SnocList Shape`: an index literal is `[a, b]ₛ`, and the graph after `ss`
  is `ss.snoc τ`.
  [The index of a typed graph](https://github.com/lean-dojo/TorchLean/blob/main/docs/AUTOGRAD.md#the-index-of-a-typed-graph)
- **Elaboration of large terms.** Tensor literals of 16,384 entries, `nn.Sequential!` chains of
  hundreds of layers and broadcasts at rank 32 now elaborate, `rearrange` does at rank 16, and the
  `autograd` tactic proves derivatives of nested `sin`, `cos` and `tanh`.
- **Kernel certificates.** `decide +kernel` builds a tensor from a function in one step per
  entry, 16,384 entries in 3.6 s, and `List.nodup_of_nodupKeys` proves a written list distinct by
  sorting one number per entry: the 256 names of a state dictionary in 7.4 s.
  [Safetensors](https://github.com/lean-dojo/TorchLean/blob/main/docs/SAFETENSORS.md)
- **Convolution initialization.** A convolution or transpose convolution without an explicit
  initialization draws its kernel from Xavier uniform with PyTorch's fans of the weight shape,
  instead of uniform on `[-0.1, 0.1]` at every width. The field is now `Conv.Config.weightInit?`.
- **Off-policy targets on the device.** DDPG, TD3 and SAC compute their critic targets inside the
  critic's objective, from the target networks where they are, so an update on CUDA reads nothing
  back to the host. `OffPolicy.Autograd.criticObjectiveDef` now takes the policy, the actor, the
  discount and the initial log-temperature, and `criticTargets` replaces `nextValues`.
- **Device memory.** Two-pass attention on the CUDA tape keeps the softmax probabilities and not
  the scaled scores, one `[rows, keys]` matrix per head, and a thread makes each CPU scalar operand
  once per value and dtype and reuses it.
- **Bits.** These operations now round differently from the previous release. Plain SGD on CUDA
  rounds `lr · g` and then the difference, as its host definition does, where the fused update
  rounded once. On CUDA the row sums of binary32 batch, group and instance normalization accumulate
  in binary64 and are rounded once, so a channel of 2^20 equal entries now normalizes to zero, and
  the rows of a batch-norm channel whose sums overflow add in the specification's order. Layers
  that now run over the whole minibatch hand cuFFT and cuBLAS wider batches, whose kernels can add
  in another order: the losses of a 1-D Burgers FNO move by 1 to 3 binary32 ulps from its eighth
  update on. The transposed convolution on CUDA sums the kernel and bias gradients of its batch
  with ATen's reduction. Grouped-query attention projects keys and values at the key-value width
  and broadcasts them to the query heads, so its key and value weight gradients sum the query
  heads' cotangents before the product with the input. Attention dropout scales each output entry
  by `1 / (1 - p)` once, which keeps every product with the dropout mask exact, where it scaled each
  kept probability. In a batch of scaled products where only some matrices are flagged, the others
  keep their native result. CUDA casts integer data from 2^53 on to binary32, binary16 or bfloat16
  with one rounding instead of two, GELU and SiLU give NaN at `-∞`, as PyTorch does, the largest
  entry of a row that holds both signed zeros is `+0`, and a convolution without an explicit
  initialization starts from Xavier uniform weights. DQN, DDPG, TD3 and SAC choose their actions
  with the forward pass on the device, whose matrix products round in cuBLAS's order, and DDPG,
  TD3 and SAC build their critic targets there too: 20,000 steps of SAC on Pendulum end at a
  return of -121.94, where the previous release gave -121.87.
  Otherwise, with deterministic algorithms, the runs we compared with the previous release (an
  MLP, LeNet-5, ResNet-20, a CIFAR-10 ViT and GPT-2) give its bits, on one GPU and on several.
  Copies between GPUs are exact, and a two-stage pipeline over two A100s (a matrix product and
  ReLU, then a matrix product) gives the bytes of both stages on one.
  The one difference we haven't traced: for a CIFAR-10 ViT of six blocks of width 192, the test
  cross-entropy before the first update, a binary64 mean over 10,000 images, is 2.35291735841,
  where the previous release gave 2.35291735842.
- **API changes.** `Session.sgdStepCUDA` is replaced by `Session.entrywiseStepCUDA`,
  `RL.DQN.polyakUpdate` by `ParamList.update` with `optim.Polyak.rule`, the one-hot
  `nn.CausalTransformer.oneHot`, `nn.CausalTransformer.objective` and
  `Data.CausalLM.oneHotSample` by the token-id models and `Trainer.objectiveDef`,
  `nn.GATConv.adjacency` and `nn.GATConv.Config.mask` by `nn.Graph`, `BatchNorm.updateRunning` and
  `BatchNorm.unbiasedVariance` by `BatchNorm.runningStatistics`, `nn.Mamba.Config.inputShape` by
  `tokenShape`, `nn.Layer.MultiheadAttention.repeatHeads` by broadcasting the projected heads
  (`expandHeads`), and `Tape.Outs.ofValues` by `Tape.Outs.positions`. The buffer operations
  `gatherRows` and `scatterAddRows` are `gatherOuter` and `scatterAddOuter` with whole rows,
  `scaledBmm` and `scaledProduct` are gone with the host guard, `LibTorch.flattenBoolMask` gives
  way to `LibTorch.uploadMask`, and `LibTorch.Buffer.reindex` takes its row and column indices as
  device buffers instead of `Array Nat`. GCN layers take an `nn.WeightedGraph`, and the attention
  functionals take their masks as data references of the interpreter. Operator records are now
  wire version 21, since masks are inputs of the graph and a cast records its source as an element
  type, so captures in the previous wire format must be regenerated. The codec's `mask?`,
  `maskEntries`, `castSourceCode` and `castSourceOfCode` are gone with their lemmas, and
  `castSourceField` and `castSource?` replace the last two. The recurrent layers and the attention
  theorems keep their statements at the old arguments. `KeepsSmooth.transformerEncoderLayer` and
  `nn.Sequential.transformerEncoderLayer.vjp_eq_fderiv` take `0 < config.normEpsilon`, since the
  epsilon is now the configuration's, and `normalizationEpsilon_pos` proves it for the default.
  `CROWNQuery.reluBounds`, `VecBounds.relu` and `propagate` take the slope precision as their first
  argument, and `none` gives the exact slopes they used before.

  </div>
</article>

<article class="update-card" id="december-2026-release" markdown="1">
  <div class="update-date">December 2026</div>
  <div class="update-body" markdown="1">

## AMD GPUs, StableHLO, Custom Operators and Reduction Orders

This release adds AMD GPU support, a StableHLO importer, user-defined operators and composable
reduction orders. TorchLean now uses Lean 4.36 and FloatLib 4.3.0, and its public names are fixed.

- **AMD GPUs.** Building with `-Krocm=true` against a ROCm build of torch runs the GPU backend on
  AMD GPUs. Model operators call ATen from that torch, and TorchLean's generated kernels are
  compiled by hipRTC. ROCm's torch also calls its devices `cuda`, so `--device cuda` selects an
  AMD GPU without changes. On an AMD Instinct MI355X with ROCm 7.2, 36 of the 37 GPU checks we ran
  pass. The exception is cross-entropy at logits whose loss is the least subnormal number, where
  ROCm's ATen kernel returns zero and TorchLean's semantics keep the subnormal. Sessions on AMD GPUs
  still use that kernel; the [GPU page]({{ '/cuda/#amd-gpus' | relative_url }}) states where its
  result can differ.
- **CUDA 12.6 to 13.5.** TorchLean builds and passes its GPU tests with the CUDA toolkits 13.5,
  13.4, 13.0, 12.9 and 12.6 and pip torch 2.13 to 2.15 on an NVIDIA A100.
  [NVIDIA CUDA]({{ '/installation/#nvidia-cuda' | relative_url }})
- **StableHLO import.** JAX, TensorFlow and PyTorch (through torch_xla) all produce StableHLO, so
  `torchlean.stablehlo` also imports programs that were never a Jaxpr. It reads a module, as text or
  bytecode, into TorchLean's IR. An operation it cannot map is refused with its name, never
  dropped. The tests run small modules produced by JAX 0.12.1, TensorFlow 2.22 and PyTorch 2.8 with
  torch_xla 2.8 in Lean and compare the results bit for bit with the producer's outputs. The
  [package README](https://github.com/lean-dojo/TorchLean/blob/main/python/README.md#stablehlo)
  lists every operation of the specification with its IR translation or the reason it is refused.
  [From StableHLO]({{ '/examples/jaxpr/#from-stablehlo' | relative_url }})
- **User-defined operators.** `custom_op gate (x y : α) : α := x * y + x` declares an operator with
  the same parts as the built-in ones: the formula at every scalar type, its tensor forms, a layer,
  tape recording and an IR operator. When the body uses only `+`, `-`, `*`, `/`, `fma`, comparisons
  and `if`, the operator also gets a GPU kernel with a proof that the kernel computes the formula,
  and derived gradient and tangent kernels. One more import registers its roundoff bound.
  Derivatives can be declared after `where`; a formula of one argument can also prove its
  derivative there.
  [Custom operators]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
- **Roundoff bounds for user code.** `roundoff` reads a function written over any scalar type and
  proves its rounding bound for every IEEE format at once. `#roundoff_check` prints that bound next
  to the actual error at chosen inputs.
  [Using `roundoff` on your own function](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/RuntimeApprox/README.md#using-roundoff-on-your-own-function)
- **Composable reduction orders.** Besides the left fold, pairwise and blocked sums and explicit
  trees, a reduction order can split its entries into blocks (`split`), distribute them over lanes
  (`stride`), combine entries half the count apart (`halving`) or run in reverse (`reverse`), nested
  freely. A composed order gets the ordered-sum bound through its tree (`ofTree`), at a depth of
  at most `ReduceOrder.depthBound`; the coverage premise holds by `rfl` when every outer order of
  the composition is built in. `#reduce_order` prints the tree, the depth and the error factor in
  four formats, and the `reduce_order` tactic proves coverage and a depth bound for a concrete
  composition, for example `((split 32 leftFold pairwise).tree 1000).depth ≤ 37`.
  [Choosing a reduction order]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }})
- **Revealed reduction orders.** `TorchLean.Reveal` recovers the tree along which a native sum or
  matrix product adds, by the method of FPRev. We prove that for any computation that adds along a
  binary tree it returns that tree, up to swapping two children. At 1,024 entries, one binary32
  entry of a cuBLAS matrix product is a tree of depth 36, and TorchLean's reproducible product is
  exactly `blocked 32`. At half precision the A100's matrix product gives nodes of eight or nine
  children: its results fit a step that adds eight products to the running sum at once, which no
  binary tree describes.
  [Revealed orders]({{ '/examples/numerical-runtime/#which-order-does-a-native-sum-use' | relative_url }})
- **Error bound for the reproducible matrix product.** Its fused multiply-add blocks are covered by
  a proved bound, as are products rounded in one format and summed in a wider one.
- **GPU memory.** A linear layer reads its weight in place through the kernel's transpose flags
  instead of keeping a copy of `Wᵀ`, and the matrix product keeps no copy it doesn't need. Results
  are unchanged bit for bit on the CPU and with the reproducible product. cuBLAS orders its
  additions differently when it reads the transposed weight in place, so its results can differ in
  the last bits.
- **Failed training steps.** A training step that fails, in the forward pass, in its update or
  after it, restores the trainer's parameters, buffers, random counter and optimizer state without
  copying a tensor.
- **Division gradients.** The gradient of `x / y` with respect to `y`, `-g · x / y²`, is formed
  without the quotient `x / y`: it divides by `y` twice, choosing the factors of each quotient to
  keep it in range. PyTorch's `-(g · ((x / y) / y))` can underflow or overflow although the exact
  gradient is finite. The GPU computes it in the CPU tape's order. Entries where a quotient or
  product would be subnormal or not finite are computed on the host, rounded once from the exact
  value, as on the CPU.
- **Tests.** The test suite keeps the checks that no proof covers: GPU kernels against the CPU
  semantics, native floats against FloatLib, file formats written by other tools, fixed bugs, and
  one short run per model family.
- **Names.** Declarations follow one naming convention: Boolean predicates are named `isX`, an
  acronym is one word (`relu`, `leakyReLU`, `parseCIFAR`), and helpers live in the namespace of what
  they are about. Public names are now fixed: new declarations follow the convention, and
  existing ones won't be renamed.

Thanks to Nicolas Rouquette, whose pull requests are in this release: tape recording in linear time
(128,000 additions went from 63.8 s to 0.159 s), NaN-ignoring `fmax`/`fmin`, powers and ordered
comparisons on device buffers, a kernel conditional in an `else` branch, and the `log1p` guard for
the cross-entropy's smallest tails.

  </div>
</article>



<article class="update-card" id="november-2026-lean-436" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## Lean 4.36 and Python Graph Import

TorchLean moves to Lean 4.36 and FloatLib 4.1.0. Imported graphs can keep supported branches and
loops and record the order of a reduction. Captures in the previous wire format must be regenerated
for operator-record version 5.

- **Control flow.** Supported PyTorch structured control flow and JAX `lax` control flow stay in
  the captured IR and run on the supplied inputs.
  [Branches and loops]({{ '/examples/verify/#branches-and-loops' | relative_url }})
- **Reduction order.** An imported reduction can store a left fold, a blocked or pairwise sum, or an
  explicit tree. Four binary32 values give a short example of why the choice matters.
  [Choosing a reduction order]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }})
- **Linear algebra.** JAX capture handles Cholesky and its updates, triangular and tridiagonal
  solves, Householder products and LU pivot permutations. The Lean library also has mathematical
  specifications and existence theorems for factorizations such as the SVD and the real Schur form.
  Connecting an imported computation to one of those specifications is a separate proof.
  [Linear algebra]({{ '/examples/jaxpr/#linear-algebra' | relative_url }})
- **PyTorch operators.** Capture covers more indexing and sorting on integer and Boolean tensors,
  transposed convolution, and convolution weights and normalization parameters computed inside the
  graph. [PyTorch operator coverage](https://github.com/lean-dojo/TorchLean/blob/main/docs/PYTORCH.md#captured-operators)

PyTorch graphs can move and convert the four supported float8 formats, and JAX captures can also
compute in those formats for supported operations. JAX complex captures keep paired real and
imaginary components through supported FFTs and elementary functions. Special functions such as
`igamma` and `betainc` have real-valued specifications and derivative proofs on stated domains.
They have no binary execution rule, so a binary reference run refuses a step that reaches one. The
[operator table]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/' | relative_url }})
lists the rules, CUDA entries and certificates of each operator.

At IEEE scalar types, LayerNorm, RMSNorm, GroupNorm and BatchNorm take the raw square root in their
normalization denominator, so a negative argument produces NaN, as in PyTorch.

Policy KL divergence uses an `expm1x` formulation adapted from Section 4.1 of
[Amos (2026)](https://arxiv.org/abs/2611.18511). Over $\mathbb{R}$, `klFromLogits` is proved equal
to the usual categorical KL. Floating-point tests cover close policies, widely separated policies
and underflowing old-policy probabilities. The
[implementation notes](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/RL/PolicyGradient.lean)
state its range caveats and remaining rounding limits. `klFromLogits` no longer takes an `epsilon`
argument.

The [numerical-runtime walkthrough]({{ '/examples/numerical-runtime/' | relative_url }}) lists the
computations that have roundoff bounds, their assumptions, and what happens when an analysis cannot
produce a bound.

  </div>
</article>

<article class="update-card" id="november-2026-proved-gradients" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## Proved Operator Gradients and Recursion over Trees

Over the reals, the gradient of each value input of the operators with a fixed number of inputs has
a certificate: at the points its hypotheses name, the stored backward is the adjoint of the Fréchet
derivative of the forward in all value inputs together. `cat` has `cat_backward_eq_adjoint`. At
kinks, such as `relu` at zero or `max` at a tie, a `convention` certificate states the stored
backward. The `op_deriv` tactic proves the same statement for a hand-written backward pass:
`fun_prop` composes the operators' pullbacks, and a wrong backward fails with the equations the
tactic couldn't close. For a custom computation, `Program.tangent` and `Program.gradient` derive
tangent and gradient programs that run on the CPU and the GPU; over the reals they compute the
derivative and its adjoint wherever the evaluation is regular. None of these theorems bounds
rounding. The [autograd proofs
chapter]({{ '/blueprint/Automatic-Differentiation/Autograd-Proofs/' | relative_url }}) runs the
tactic on softplus.

Recursive functions over user-defined inductive types run on the GPU. A type that derives
`Sig.Inductive` is stored by levels, and `Fold.of` turns a structurally recursive function into a
fold that launches one kernel per level, with a proof that the fold computes the function.
Hylomorphisms expand their calls on the GPU, and unfolds build trees in device memory. Inside
kernels, checked tables give FloatLib's correctly rounded `exp`, `expMinus1`, `log` and `logPlus1`
in formats of at most 20 bits. The [custom computations
example]({{ '/examples/custom-computations/' | relative_url }}) folds a tree and reports
measurements with their conditions.

  </div>
</article>

<article class="update-card" id="november-2026-operator-table" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## One Operator Table, Attention Rounding and Library Formulas

CPU tensors and CUDA buffers share one autograd tape. Both record operators from `TorchLean.Op`,
the same table used by the verifier's graph lowering. It covers elementwise functions, gathers,
scatters, sorts, convolution, normalization, attention and losses. Every operator carries its
attributes and typed ports. For the supported scalar capabilities, `Op.rule?` supplies the forward
map, pullback and prepared node. Each recorder has its own entry point: `Tape.apply` for CPU
tensors, `LibTorch.Tape.apply` through the operator's entry in `LibTorch.OpKernel.ofOp` for CUDA
buffers, and `IR.record` in the lowering. On the CPU, a node's pullback computes contributions only
for the parents that need a gradient. A CUDA entry calls LibTorch kernels, and no theorem relates
them to the rule. No theorem relates the recorded graph to the program it was recorded from either.

Ports also carry indices and Booleans, so `sort`, `topk`, `argmax` and the comparisons return them,
and `gather`, `scatter` and `select` take them. Configured formats compute the inverse
trigonometric functions correctly rounded. Both importers, the `torch.export` capture and the Jaxpr
importer, map a framework operator to a registered one for the attributes, element types and
inputs the capture accepts, and unsupported configurations raise an error during capture. The
[operator table
chapter]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/' | relative_url }})
lists the operators by family, with the framework operators the importers refuse, and the
[PyTorch interop notes](https://github.com/lean-dojo/TorchLean/blob/main/docs/PYTORCH.md) record,
operator by operator, where the import follows a framework kernel and where it differs from eager
PyTorch.

Every operation node of `IR.Graph` holds a registered operator, and a node can have several outputs.
The graph also records its inputs and constants. The `torch.export` capture and the Jaxpr importer
write typed programs over these operators in one JSON format, `torchlean.ir`, which `IR.loadFlow`
checks and loads (`IR.load` handles artifacts without control flow). Interval propagation runs on
these graphs. For scalars with lawful endpoint operations, `TorchLean.CROWN.Op.runIBP_encloses`
proves that its boxes enclose a successful real run of the graph, not a native run. The [IR
chapter]({{ '/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/' | relative_url }})
defines the graph and its evaluation.

FloatLib's `roundoff` tactic applies an operator's proved bound wherever that operator occurs, so a
composite computation such as two-pass attention gets its bound as a chain of its operators'
bounds. It reads tensor entries through checked storage laws. Native `Float32` has no numerical
rule in that analysis.

Attention also has a direct analysis. Over the reals, FlashAttention's online softmax gives the
two-pass result for every block partition and mask, and `onlineAverage_error` bounds its rounding
in every IEEE format, with gradual underflow. The bound takes the scores as inputs, so it leaves
out the rounding of the score product. At 4096 keys in blocks of 128, with binary32 precision,
scores of magnitude at most $2^{23}$ and values of magnitude at most one, the output is within
`2.9e-5` of the softmax average. For a pre-normalization transformer block at GPT-2-small sizes, a
theorem bounds the block in binary32 or binary64 within `0.589` of the exact block per token in
Euclidean norm. Its hypotheses are bounds on the exact stages and the weights, and its stores are
unrounded. It covers the op-table block run on the rounded-real carrier of the format, whose
rounding has no upper exponent bound, so nothing overflows. The
[numerical runtime example]({{ '/examples/numerical-runtime/' | relative_url }}) shows the
`roundoff` theorems.

Fifteen formulas from PyTorch, JAX, Transformers, TRL, Stable-Baselines3, diffusers, PyTorch
Geometric, TensorFlow Probability, torchvision and xLSTM are now written with TorchLean's scalar
operations. Each comes with an input on which the kernel checks that it fails in an IEEE format,
and with a stable formula that doesn't fail there. They check the formulas as written in Lean, not
the installed libraries. The [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }}) links to them.

  </div>
</article>

<article class="update-card" id="october-2026-one-tape" markdown="1">
  <div class="update-date">October 20, 2026</div>
  <div class="update-body" markdown="1">

## One Tape, One Training Path and Mixture of Experts

CPU and CUDA use the same autograd tape structure and dense backward traversal. CUDA training also
has a sparse traversal that releases intermediate gradients as it goes. Trainers record on the
device selected by `device`; the `autograd` transforms record typed graphs for gradients, JVPs,
VJPs and HVPs.

`Trainer.RunConfig` extends `Session.Config`, so a parsed runtime configuration can supply the
device and seed when a trainer is created:

```lean
def trainer (model : nn.Sequential [2] [1]) (runtime : Trainer.RunConfig) : Trainer [2] [1] :=
  Trainer.create model
    { runtime with optimizer := optim.adam { lr := 0.03 }, objective := .mse }
```

Learning-rate schedules live in `Trainer.Schedule`, and training logs record the run's settings as
an `ExperimentLog`. The [run-configuration chapter]({{ '/blueprint/Machine-Learning-and-Training/Run-Configuration/' | relative_url }})
documents device selection, arithmetic and train/evaluation mode.

Mixture of experts is new: `nn.moe` and `nn.moeMLP`, a `topkMask` IR operation with CPU and native
CUDA implementations, and PyTorch MoE import. Configured-precision GPU arithmetic does not support
the mask operation. The specification, `TorchLean.MoE`, comes with a proof that over `ℝ` the dense
layer equals Mixtral's sparse block.

Routing follows the same backend selection and audit as other operations. PyTorch captures retain
finite-score and strict-cutoff-gap assumptions as unchecked metadata for partial top-k selection;
a sample comparison does not prove those assumptions for other inputs.

`CROWNNode.check` checks node certificates with optional ReLU phases. The phased α-CROWN runner
uses those phases without β multipliers or branch-and-bound search. The verifier's default method
is `crown`, which runs directed CROWN on a rounded scalar. The
[verification example]({{ '/examples/verification/' | relative_url }}) gives the commands and the
certificate assumptions.

  </div>
</article>

<article class="update-card" id="october-2026-lean-435" markdown="1">
  <div class="update-date">October 2026</div>
  <div class="update-body" markdown="1">

## Lean 4.35 and Numerical Fixes

TorchLean, Mathlib and the documentation tools move to Lean 4.35. This release fixes computations
near zero, at very large magnitudes and across the CPU/GPU boundary. Softplus keeps small
negative-tail values, log-cosh stays finite for large residuals, and the log and reciprocal
gradients avoid unnecessary overflow in intermediate expressions. Integer-to-binary casts report
overflow even when directed rounding returns a finite value, using FloatLib's status classifier.

Power derivatives keep the original inputs when an intermediate overflows or underflows. For a
positive base, this includes derivatives where both the base and the exponent vary. The recovery
uses FloatLib enclosures and accepts a result only when both bounds round to the same value,
including every coefficient of a nested dual. It has a bounded refinement budget; unsupported
domains and inconclusive bounds keep the ordinary result.

Attention backward keeps the original contractions through softmax, including the biased and
dropout paths, instead of trying to recover a finite gradient from an already infinite tensor. The
compound operation has real-valued derivative and JVP/VJP adjoint proofs. Native recovery can
transfer finite operands to the CPU; these proofs do not verify the external GPU kernels.

Numerical certificates now cover the reference scaled matrix product, including recovery when the
unscaled contraction overflows. The scale is a checked scalar operand. The range rule has a
real-enclosure proof, and binary32 replay checks the concrete execution separately. The rule still
rejects native implementation-defined reduction policies.

Typed graphs now count random draws rather than tensor nodes, matching the eager seed stream. This
changes the masks of earlier seeded typed-graph runs. Verifier IR lowering rejects random draws
instead of substituting a different mask; eager and typed-graph dropout remain available.

Rounded CROWN uses directed bounds and starts propagation from the requested input box. ODE
corridor endpoints and time bounds round outward. Eager single-output backward passes skip
unreached nodes, so an unused singular computation cannot contaminate a gradient. Reached nodes
still run their backward rules, even when their cotangent is zero.

New proofs include binary32 reduction bounds over the tree's own representable operands, an AdamW
denominator margin that admits a zero-gradient first step, and replay-buffer theorems about stored
contents and FIFO order. ODE corridor theorems require a real-valued interpretation with stated
enclosure and differential-equation hypotheses; discrete binary32 samples do not establish those
hypotheses.

The dense backward sweep over a tape lowered from a proof-carrying graph (`Tape.GraphData.toTape`)
has a Fréchet-derivative theorem over ℝ: `Tape.Graph.backwardDenseAll_eq_fderiv` connects the
lowered tape's result to the derivative of the graph's real semantics. No runtime path sweeps a
lowered tape. The CPU eager tape is linked node by node
(`TorchLean/NN/Tape/Apply/Correctness.lean`). The IR shape soundness and CROWN enclosure theorems
are about their respective Lean models. Applying these results to rounded arithmetic or LibTorch
execution also requires the numerical and native-runtime assumptions in the
[proof-systems chapter]({{ '/blueprint/Formal-Verification-and-Certificates/Proof-Systems/' | relative_url }}).

  </div>
</article>

<article class="update-card" id="october-2026-custom-computations" markdown="1">
  <div class="update-date">October 2026</div>
  <div class="update-body" markdown="1">

## Custom Tensor Computations

Tensor computations written as ordinary Lean functions now run on the CPU or a GPU without a CUDA
implementation. The device is chosen when the function is run:

```lean
import TorchLean.NN.Kernel.Function
import TorchLean.Tensor.Literal
open TorchLean

def square := fun (x : Float32) => x * x
def input : Tensor Float32 [3] := [1, 2, 3]

#eval square.run input
-- [1.000000, 4.000000, 9.000000]

def onGpu := square.run input (device := .cuda)
```

The CPU is the default and evaluates the original Lean function. The GPU supports native FP32/FP64
and FloatLib's configured binary formats, including binary128. Where hardware arithmetic matches
the format, it is used. Wider or custom formats store each number in several integers and do the
arithmetic on the GPU, keeping the extra precision.

Functions can take parameters, branch on a value, or combine two tensors with `f.zipWith`. For
computations such as row sums and repeated updates, `Program.of` reads tensor entries and writes
ordered loops. It also recognizes recursive functions whose parameters stay fixed and whose step
count decreases by one. Scalar types or formats that only the CPU supports keep their precision on
the CPU, with a diagnostic. Unsupported code for a GPU-capable type and execution failures return
errors.

Lean checks that the compiled expression agrees with the function as written. For native
FP32/FP64, we also prove that lowering and source generation preserve that expression, assuming the
stated arithmetic and memory behavior. That proof doesn't verify NVIDIA's compiler or hardware. For
configured formats, GPU results are compared against FloatLib; the CUDA implementation of that
arithmetic is not proved correct. Standard model operations use LibTorch.

### Gradients

The same function records on the tape when it is called with `grad := true`:

```lean
#eval do
  let result ← square.run input (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- [1.000000, 4.000000, 9.000000]
-- [2.000000, 4.000000, 6.000000]
```

Whole-tensor functions such as sums and rank-two matrix products use the same call. Shapes and
storage come from the input; tensors captured by the function stay constant. The frontend checks
that the recorded expression matches the function.

The GPU tape keeps binary32 for `Float32` and binary64 for `Float`, including saved values,
gradients, optimizer state and checkpoints. Configured binary arithmetic records on the same tape,
keeping complete words for saved values and gradients. Addition, subtraction, multiplication,
division, negation and scalar traversal can be recorded, including in binary128. Native model
operators and optimizer checkpoints require their native dtypes.

Scalar conditionals record the chosen branch, and fixed-parameter recurrences record each step.
GPU branch decisions synchronize to Lean; arithmetic and backward computations stay on the GPU.
Recording keeps the intermediate values needed for the backward pass and launches operations per
step; forward-only execution can use one compiled loop instead. The step count must not depend on
the input being differentiated. At a branch boundary, the recorded gradient need not be a
derivative. Arbitrary indexed programs need their own backward computation.

The [custom computations example]({{ '/examples/custom-computations/' | relative_url }}) covers
gradients, parameters, row sums, recursive updates and binary128 arithmetic. The
[guide chapter]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Custom-Tensor-Computations/' | relative_url }})
explains the precision choices and proofs.

  </div>
</article>

<article class="update-card" id="september-2026-libtorch" markdown="1">
  <div class="update-date">September 2026</div>
  <div class="update-body" markdown="1">

## CUDA Through LibTorch

The CUDA backend calls LibTorch for tensor operations from C++, while the model definitions and the
autograd tape stay in Lean. Matrix products, convolutions, pooling and reductions call ATen through
`csrc/libtorch/torchlean.cpp` and `csrc/libtorch/conv_pool.cpp` under a no-grad guard. TorchLean
owns differentiation and the saved buffers used by its local reverse rules.

Attention composes matrix products and softmax in Lean, including its local VJP, and the tape owns
Q/K/V and the saved probabilities. Full score matrices use memory quadratic in the sequence length.
Spectral models likewise compose FFT, frequency mixing and inverse FFT through the numerical
primitives. LibTorch, its compiler, the CUDA libraries and the hardware remain outside Lean's proof
kernel.

Select the SDK with `-Klibtorch_home=PATH` or `TORCHLEAN_LIBTORCH_HOME`; a CUDA-enabled pip PyTorch
installation works as the SDK root. The [SDK notes](https://github.com/lean-dojo/TorchLean/blob/main/csrc/libtorch/README.md#torch-versions)
record the tested versions and GPU checks; other SDK versions need their own CUDA suite results.
Build with `-Kcuda=true`, then select `--device cuda` or `--device gpu`. An unavailable GPU is an
error. The default CPU build needs no SDK or toolkit.

The backend reports name the CUDA comparisons kept in the test suite. Other GPU operations rely on
LibTorch's implementation. The default GPU profile allows that assumption; the strict checked
profile rejects it. The [installation guide]({{ '/installation/' | relative_url }}) lists platform
requirements and backend selection.

  </div>
</article>

<article class="update-card" id="september-2026-floatlib" markdown="1">
  <div class="update-date">September 2026</div>
  <div class="update-body" markdown="1">

## Scalar Precision with FloatLib

Precision is now a parameter of tensors and models. FloatLib supplies the scalar arithmetic and
rounding theory. `ExecFloat.Binary 8 23` gives binary32 and `ExecFloat.Binary 15 112` gives
binary128; valid custom widths use the same API.

A wider type matters only if the extra digits reach the computation. For example, binary128 can
represent $1+2^{-100}$, while binary64 rounds it to 1. The
[tensor chapter]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
constructs that parameter directly from a rational, keeps it through a typed affine model, and
compares its forward value, input derivatives and `nn.sgdStep` update with an elementary
calculation. This uses software arithmetic on the typed CPU path. `trainer.open (.cpu α)` also
keeps the chosen scalar in supervised samples, predictions, loss, reports and checkpoints. These
typed sessions run on the CPU and reject custom backend profiles. Their results carry no lowered
model, so `Result.verify` on them raises an error. Initialization and optimizer settings enter
through `Float`. The ordinary trainer's `ieee` option selects binary32.

The numerical proofs distinguish rounded trees from exact accumulation followed by one final
rounding. Their intermediate values can differ, so an error theorem for one does not justify the
other. FloatLib's native Float32 addition and subtraction theorems require finite operands; its
square-root theorem covers every input through NaN-canonicalizing native export. These logical
results remain separate from compiler and hardware conformance.

FloatLib also supplies interval, affine-quantization and reduction-tree mathematics. Users can
choose the grouping and input order of a reduction tree, use a real quantization scale with their
own rounding rule, or construct interval bounds with binary, decimal or posit endpoints. TorchLean
supplies the tensor lifts and backend contracts. Its numerical graph certificates use binary32
endpoints.

The [floating-point chapter]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
documents the scalar API and numerical proofs, including `interval` bounds for real powers,
`Real.logb` and inverse hyperbolic functions.

  </div>
</article>

</div>

# TorchLean tests

We test TorchLean against recorded PyTorch and JAX results, ONNX captures, LibTorch on a GPU, the C
kernels in `csrc/`, host floating-point arithmetic, CPython, mpmath, NumPy and scikit-learn.

We also test NPY, CSV, PPM and certificate files, check that the PyTorch exporter rejects
unsupported inputs, test the `roundoff` metaprograms and run a short training job for each model
family. When we fix a bug we keep a regression test here.

`scripts/lake.sh test` runs `nn_tests_suite`, whose entry point is `Suite.lean`.

## Running the tests

```bash
scripts/lake.sh build TorchLeanTest
scripts/lake.sh test
```

`scripts/lake.sh exe nn_tests_suite` runs the suite directly. It runs the checks on
`TORCHLEAN_TEST_JOBS` threads (by default the hardware threads, at most 8): the CUDA checks, when
they run, one at a time on one of them, each after the host runs it compares with, and the host
checks on the others (`TorchLeanTest.Harness.runChecks`); each check's output is printed whole
when it ends, with its time. Without LibTorch it prints
`CUDA kernels: skipped (LibTorch not linked)`. Two variables turn a skip into a failure:
`TORCHLEAN_REQUIRE_INTEROP=1` when a Python package a check needs is missing, and
`TORCHLEAN_REQUIRE_CUDA=1` when LibTorch is not linked. A suite built with LibTorch (`-Kcuda=true`
or `-Krocm=true`) fails when no usable GPU device is visible. The CUDA rules hold for every
selector (`examples`, `checks`) and for `tree_tests` (`TorchLeanTest.Harness.Runtime.cudaChecks`).
The Python rule holds in the suite's checks that need `numpy` and `onnx` (with `jax` and `torch` for
the ONNX import), `numpy` and `safetensors` (with `torch` and `transformers` for the Hugging Face
models),
`gymnasium` or `torch` (`TorchLeanTest.Harness.checkInteropDependency`), and in
the cases of `scripts/checks/test_python_boundary.py`, which the suite runs, that need PyTorch or
JAX and the built `verify`. A PyTorch before 2.13.0 or a JAX before 0.12.1 counts as missing in
both. `tree_tests` calls no Python.

```bash
TORCHLEAN_REQUIRE_INTEROP=1 scripts/lake.sh -Kcuda=false test
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
```

The first command needs the Python packages listed in [CPU checks](../scripts/README.md#cpu-checks)
and the second the SDK described in [LibTorch CUDA build](../scripts/README.md#libtorch-cuda-build).
`TORCHLEAN_RGEMM_PROBE` names one refused call of the reproducible product,
`TORCHLEAN_DEVICE_PROBE` one refused operation on buffers of two devices and `TORCHLEAN_GRAPH_PROBE`
one refused host computation on configured buffers of incompatible storage or one refused pooling
whose positions overflow a native size; the suite then makes only that call, and
`CUDA/Matmul.lean`, `CUDA/Devices.lean` and `CUDA/Graph.lean` start each refusal this way in a
fresh process. `TORCHLEAN_LARGE_CHECKS=1` adds two checks of `CUDA/Elementwise.lean` at `2^29`
entries, the maximum's pullbacks of a scatter and along an axis whose counts stay small, which hold
up to 20 GB on the device and 12 GB on the host.
CI (`.github/workflows/ci.yml`) runs `lake test` on the CPU profile without either
requirement, so the interoperability cases whose packages it lacks and every CUDA check skip there.

## What each directory checks

- `CLI/`: `Recipe.lean` checks that the recipe flags of `CLI.Training.RecipeOptions` parse into
  their optimizer, schedule and smoothed targets, and that bad values are refused.
- `CUDA/`: the LibTorch CUDA kernels and runtime against the CPU tape, the host's scalar
  operations or the bits of a specification: softmax, attention, elementwise operators, gather,
  scatter and embedding, the selective scan, the real FFT, the deterministic sum, convolutions as
  products of their windows, the generated reproducible product (`Matmul.lean`) and generated
  kernels (`Generated.lean`, `KernelGradient.lean`), graph evaluation, CUDA graph replay, batched
  layers, initial parameters, training steps in every format, the trainer's state, buffer updates,
  providers, sweeps, several devices, mixtures of experts, schedules and tied parameters. The
  classical models (`LinearRegression.lean`, `LogisticRegression.lean`, `SVM.lean`, `PCA.lean`,
  `GMM.lean`, `Classifier.lean`) run their objectives and gradients on CUDA against the CPU session
  and the typed graph. `Stress.lean` checks the random draws, the release of a buffer, malformed
  lengths, buffers of 200003 entries and fixed bugs of the CUDA tape. `Suite.lean` runs them.
- `Data/`: `NPY.lean` decodes `.npy` payloads bit for bit. `Text.lean` checks the decimal parser
  behind CSV cells, CLI float flags and certificate numbers, the CSV final newline and the PPM
  writer. `Readers.lean` checks the exact-length reader and the loader's epochs.
- `Examples/`: example models of `TorchLeanExamples` by family, each trained on the host until it
  learns: the perceptron (`Supervised.lean`), the convolutional classifier (`Vision.lean`), GPT-2
  (`Sequence.lean`), the autoencoder and the diffusion model (`Generative.lean`), and the
  physics-informed network and the Fourier neural operator (`Operators.lean`). Each but the
  physics-informed network repeats its first steps on CUDA against the host run.
  `Operators.lean` also checks the physics-informed network's second derivative and the gradient
  through it in native `Float` against binary128 and central differences, and the native `Float32`
  iterates of the complex regression against their closed form.
  `nn_tests_suite examples <family>` runs one family.
- `Floats/`: the native binary32 operations against FloatLib's model. `NativePrimitivesMain.lean`
  is the root of the `native_float32_parity` executable, which compares the host's binary32 `add`,
  `mul`, `div` and `sqrt` with `ExecFloat.Binary 8 23` and with `--emit-cases` prints the
  reference bits that `scripts/checks/cuda.sh parity` runs. `DirectedConversion.lean` checks the
  native binary64 to binary32 conversion, and `HalfPrecision.lean` checkpoints, optimizer
  validation and CPU training in FloatLib's native binary16 and bfloat16. `Float32Semantics.lean`
  runs the forward and reverse pass of the `float32_semantics` example network in native `Float32`
  and in `Binary32` and compares them bit for bit.
- `GPU/`: `Main.lean` is the root of the `gpu_checks` executable, which runs a subset of the device
  checks of `nn_tests_suite` and `tree_tests` one per process, for a GPU node that runs only them
  (`scripts/amd/lease.sh`), and needs a build with `-Kcuda=true` or `-Krocm=true`. The other CUDA
  checks, among them the CUDA trainings of the models and the CUDA steps of the model families
  against their host runs, run only in `nn_tests_suite`.
  `gpu_checks list` prints the names of the checks, and `gpu_checks <name>` runs one.
- `Harness.lean` and `Harness/`: the assertions, the tolerance comparisons, the runner of the
  checks on several threads (`Harness.runChecks`), the CPU and CUDA tape comparisons
  (`Harness/CUDA.lean`), the exact and binary128 references and central differences of the model
  checks (`Harness/Exact.lean`, `Harness/Gradient.lean`, `Harness/Model.lean`,
  `Harness/Sequence.lean`), the built executables run as subprocesses (`Harness/Process.lean`),
  the IR evaluator compiled once (`Harness/Rule.lean`) and the CUDA policy of the executables
  (`Harness/Runtime.lean`).
- `Init/`: `Seed.lean` checks that concurrent draws from the global seed stream take each seed
  once.
- `Interop/`: L-BFGS against `torch.optim.LBFGS` from the same start (`LBFGS.lean`): Rosenbrock's
  function word for word over eight steps with and without the line search, and a least-squares
  MLP through `nn.ObjectiveModule.lbfgs`, also after ten steps of Adam, with PyTorch's evaluation
  and iteration counts and within 16 times the distance from PyTorch of PyTorch's own runs from
  the start moved by one ulp, for as long as those stay within a relative `1e-5`, on the CPU and,
  as a check of `CUDA/Suite.lean`, on CUDA. Training-recipe pieces against PyTorch in binary64
  (`Recipe.lean`): SGD, momentum SGD and Adam with coupled weight decay against `torch.optim.SGD`
  and `torch.optim.Adam` at `weight_decay=0.1` over twenty steps of a quadratic, within a
  relative `32 · 2⁻⁵²` (8.5 · 2⁻⁵² at most, measured), and without it the words of the plain
  update; `Schedule.multiStep` against
  `MultiStepLR`; `Loss.smoothedTarget`'s label smoothing, in torch's form and ViT-CIFAR's, against
  `torch.nn.functional.cross_entropy(label_smoothing=ε)` and ViT-CIFAR's loss; and
  `Schedule.warmupCosine` against the rates of PyTorch's `SequentialLR` of `LinearLR` and
  `CosineAnnealingLR`. The numbers of `Trainer.StepLog`'s files, read back by CPython's `json`
  with their binary64 bits (`StepLog.lean`). The
  checked-in MLP, CNN and transformer weights against PyTorch's recorded outputs
  (`PyTorchRoundtrip.lean`), the JSON naturals of artifacts, certificates and rollouts
  (`RL.lean`), ONNX models through `torchlean.onnx`, one of them trained as an imported layer
  (`ONNX.lean`), and safetensors files and Hugging Face checkpoints read and written by the
  library's codec (`Safetensors.lean`).
  `IRPyTorch.lean` runs in PyTorch on the CPU the modules `PyTorch.emit` writes and compares them
  with `Graph.eval`: SiLU and both GELU formulas at `±∞`, `±0` and a NaN, with their autograd
  slopes at `±∞`, then in binary64 and binary32 the extrema and `relu` at signed zeros and NaNs, a
  product whose partial products overflow, an empty mean, the values and indices of `topk` at ties,
  the draws of one key, `mulDiv` and the tangent graphs of `1 / y`. Each graph is refused at
  `nativeKernels := false` exactly when it has a row of `PyTorch.nativeRow?`. Without `torch` it
  skips itself.
  `PyTorchEmit.lean` checks at elaboration time, without Python, the graphs `PyTorch.emit` refuses
  (dangling node outputs, constants of another shape than their port, contractions past the 52
  einsum letters, rows written only at `nativeKernels := true`, the training script of a graph
  without exactly one output, two reads of one slot as different tensors, input nodes reading one
  argument at contradictory ports, a class name the module uses otherwise, such as `_MulDiv` or
  `super`, and a layer normalization over no axes or an empty axis) and the lines of its fixed bugs:
  `mulDiv` through the `torch.autograd.Function` of its pullbacks, `fmax` and `fmin` selecting the
  operand their pullbacks name at a tie of opposite zeros, a broadcast iota read from a buffer, the
  mean squared error where the squares overflow, a replacing scatter whose updates collide, the
  detached frozen operands of a batch normalization, an epsilon that reads a state slot read from
  its attribute, every output returned, one attribute per state slot, a parameter only when
  trainable, a flip naming a repeated axis once, and a training step taken only where the loss has a
  gradient.
  `Tensor/Frexp.lean` checks that `torch.frexp` is written only at `nativeKernels := true`.
- `IR/`: recorded captures through TorchLean IR. `MoEImport.lean` reads a `torch.export` capture
  of Mixtral's mixture-of-experts block, `TupleImport.lean` captures of `lax.top_k`, `topk`,
  `sort`, `cummax` and `frexp`, and `PrimitiveImport.lean` twelve JAX and PyTorch captures of
  random bits, loops, integer division, scales, reductions, selections, scatters, backward
  operators and Python's arithmetic on numbers read by `.item()`, each against the framework's
  output words. `Pointwise.lean` runs one-node artifacts against the words of eager PyTorch 2.13
  on CPU, and `Matmul.lean` the matrix products of the captures against
  `IR.inferMatmulOutShape`. `Capture.lean` writes Lean's op table for the Python bridge.
  `Export.lean` exports three of the captures as the Lean module that
  `torchlean.verify(..., export=...)` writes and compiles each with `lean`, which checks its proofs
  of decoding and `Program.check`.
- `Models/`: the classical models against scikit-learn, NumPy and PyTorch, from the values that
  `scripts/checks/classical_reference.py` prints (`LinearRegression.lean`,
  `LogisticRegression.lean`, `SVM.lean`, `KNN.lean`, `NaiveBayes.lean`, `Trees.lean`, `PCA.lean`,
  `GMM.lean`, `HMM.lean`, `Hopfield.lean`, `Classifier.lean`), T5 against Hugging Face
  `transformers` (`T5.lean`), the trainings of GAT and word2vec on the CPU and CLIP on CUDA
  (`Learning.lean`), the k-means++ and Lloyd fit in native `Float` against the same fit over `ℚ`
  (`KMeans.lean`), the reverse DDPM step in native `Float` against the step over `ℚ`
  (`Diffusion.lean`), and, against binary128, the VAE's KL term in native `Float` and `Float32`
  with its `Float` gradient (`VAE.lean`) and a Glow step's image, log-determinant and inverse in
  `Float` (`Flow.lean`). `GCN.lean` checks the GCN's
  loss and gradient in native `Float` against `ℚ` and trains it to tell whether two marked nodes
  of a ring neighbour, `MAE.lean` checks the masked patch reconstructor against binary128 and
  trains it on affine images, and `CausalTransformer.lean` checks the tied token table's gradient
  against binary128. `Mamba.lean` checks the Mamba layer against its recurrence in binary128 and
  native `Float` and trains a Mamba language model to recall the first token, its first steps
  also on CUDA. `VQVAE.lean` and `GAN.lean` train a VQ-VAE and a GAN on clusters of points,
  and the GAN's first steps run on CUDA against the CPU run.
  `Layers.lean` checks native layers on the CPU against their equations in binary128: the stored
  sinusoidal table, masked online attention, the spectral convolution, an LSTM from a nonzero state
  and the selective scan with shared coefficients.
- `OpTable.lean`: the gradients of `scatter_reduce` against torch autograd's, of `leaky_relu`,
  `softplus` and `clamp` where torch's conventions decide them, and the values and slopes of both
  softplus tails below the threshold within the roundings of torch's and the rules' computations.
- `Profiler.lean` and `Profiler/`: the profiler's recorder, analysis, schedules, comparisons,
  captures, exports and runs, its automatic spans on a CPU training (`Trainer.lean`) and the
  operators' static cost (`Work.lean`). `Alone.lean` is the root of the `profiler_alone` executable,
  which imports only the profiler's modules and records a capture on two threads, so its link
  shows that the profiler needs none of TorchLean's other native code.
- `RL/`: `PolicyKL.lean` checks the policy KL divergences against 100-digit mpmath, and
  `CartPole.lean` the Lean CartPole against Gymnasium's `CartPole-v1` and a short PPO training.
  `DQN.lean` trains DQN on the GridWorld of `dqn_gridworld` to its optimal greedy return and near
  the closed-form action values. `Losses.lean` checks the CPU tape gradient of SAC's actor loss
  against central differences of the loss written out on the host, with its two stops, and that of
  PPO's loss, with the clip on and off, against the gradient written out on the host, with the
  derivatives in the old log-probabilities zero where the clip binds, and that of AlphaZero's loss
  against central differences of the loss written out on the host; and the CUDA tape against the
  CPU tape. `OffPolicy.lean` checks that `RL.OffPolicy.train` restarts episodes from its `reset`
  function, evaluates from its `evaluationStarts` and calls `onStep` after each update, and that
  agents save their parameters.
- `Tape/`: `BufferPlan.lean` checks that a configured scalar refuses a native device dtype.
- `Tensor/`: `Elementary.lean` against 400-digit mpmath, CPython's `cmath` and numpy,
  `Elementwise.lean` against IEEE 754-2019, Python's `%` and `jax.lax.sign`, `EinopsLexer.lean`
  against the Unicode predicates of CPython 3.12.13, `FMA.lean` the native `fmaf` and `fma`
  against the single rounding of IEEE 754, and `Frexp.lean` against `torch.frexp` and C's
  `frexp`. `Operations.lean` and `Storage.lean` run the C kernels of `csrc/cpu/torchlean_tensor.c`
  against the host's scalar operations, and `ReduceOrder.lean` checks the compiled folds of
  reduction orders against bracketings written out by hand and against their trees.
  `RandomGamma.lean` holds the fixed bugs of `Random.betaScalar` on `Float` where a gamma draw
  underflows: a NaN shape in either position, and both shapes `1e-20` or both `1e-320`.
- `Tree/`: `Main.lean` is the root of the `tree_tests` executable. It runs tree arenas, folds,
  folds compiled with `Fold.of`, hylomorphisms, unfolds, scalars held as their encodings and unary
  functions as kernel tables on the device when LibTorch and a device are available, and compares
  every result with the host computation bit for bit.
- `Verification/`: the readers of certificate files written by other tools
  (`CertificateParsing.lean`, `CertificatePreconditions.lean`, `CameraCertificates.lean`), the
  α,β-CROWN exporter at the leaf checker (`AbCROWNExport.lean`), checkpoints in PyTorch's
  state-dictionary layout as operator graphs (`BuilderImport.lean`), the interval passes in the
  host's `Float` against exact references (`HostBounds.lean`), the CROWN node verdict
  against its binary32 replay (`CertificateVerdict.lean`), the bundled certificates of the built
  `verify` executable (`Bundled.lean`), a GPT-2-small block run on the host and on CUDA within its
  proved rounding bound (`BlockRounding.lean`), and the refusal of a recording whose local
  multiplication subtracts (`Recorder.lean`). `RoundoffMatcher.lean` checks that the
  splitter and equations of a private matcher, of this module or an imported one, are realized
  again after a restored state dropped them, from the matcher they belong to when
  `RoundoffMatcherTwin.lean` has a private matcher of the same name. `RoundoffMeaning.lean` checks
  which analyses are conditional, what is read from a bound's statement, and that the meaning of a
  constant, which the record of a route's analysis keys on, follows the constants it uses.
  `RoundoffReuse.lean` checks that `#roundoff_propagation` on a route whose propagation theorem an
  imported module declares applies that theorem and declares nothing.
  `RoundoffDiscrete.lean` checks that the discrete reading has no reading of the bits of a native
  `Float32`, which tell `+0` from `-0`. `OpCert.lean` checks that `op_cert` rejects and registers
  nowhere a certificate of `relu` under two premises on the rank that `omega` refutes after
  `simp_all` leaves them open.

`Suite.lean` also runs the native `Float32` softmax cross-entropy example of
`TorchLeanExamples/DeepDives/Floats/RoundingBugs.lean`. In a build without LibTorch its
`runUnlinked` checks the backend that `csrc/libtorch/unavailable.c` generates from `abi.h`: device,
counter and setting readings of zero, and IO actions, a CUDA session among them, refused.

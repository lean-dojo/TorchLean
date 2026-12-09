# Deep Dives

These files go further than the quickstart: advanced autograd, floating-point semantics, rounding
failures in standard and library formulas, sequential models, IR shape behavior, widgets, PyTorch
export, graph-based verification, and the certificate of one Muon optimizer step.

Most deep dives are single files at the top level. Three subdirectories hold the rest:

- [`Floats/`](Floats/README.md): the `Floats/` files listed below, plus `LibraryBugs.lean`,
  `LossBugs/`, `ProbBugs/` and `Stable/`.
- `Sequential/`: `MLP.lean`, the model that `Sequential.lean` runs.
- [`Stability/`](Stability/README.md): `RidgeRegression1D.lean`.

| File | Command or action | What it shows |
| --- | --- | --- |
| `AutogradTransforms.lean` | `scripts/lake.sh exe torchlean autograd_transforms` | `jacrev` and `hessian` for tensor functions, `jvp` and `hvp` for model state, `Loss.detach`, repeated and mixed input derivatives up to the third, and proofs that a custom operation, a recorded graph and a model derivative call differentiate correctly. |
| `TensorOperations.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.TensorOperations` | Indexing, reshaping, `einsum` (the tensor-pattern syntax needs `open scoped TorchLean.Einops`), elementwise operations, and tensor widgets. |
| `Floats/Float32Semantics.lean` | `scripts/lake.sh exe torchlean float32_semantics` | Native binary32 execution compared with the bit-level IEEE reference. |
| `Floats/GraphNumericalCertificate.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.Floats.GraphNumericalCertificate` | Range certificates and bit-level IEEE replay for a small graph and a two-layer MLP. The exact-real enclosure needs a separate proof. |
| `Floats/RoundingBugs.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.Floats.RoundingBugs`, and `scripts/lake.sh test` runs its Softmax Collapse checks | Softmax Collapse, cancellation in the cosine loss and the Gini impurity, the probability clamp at `1 - epsilon` in cross-entropy and binary cross-entropy, the cosine loss at a nonpositive epsilon and the two-pass variance: each standard formula, its kernel-checked counterexamples in binary32, bfloat16, binary64 or binary16, and the theorem about the stable formula. At the teacher logits the kernel also decides that the distillation gradient is zero. |
| `Floats/RoundingBugs/SoftmaxSign.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.Floats.RoundingBugs.SoftmaxSign` | The sign of the cross-entropy gradient of a one-hot target in every IEEE format and at every length, and the two-level normalizer that keeps the binary16 target gradient the one-level formula sets to zero. |
| `Stability/RidgeRegression1D.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.Stability.RidgeRegression1D` | The replace-one uniform stability of 1D ridge regression over `ℝ`, its rounding in any configured IEEE format, and a binary32 run. |
| `Sequential.lean` | `scripts/lake.sh exe torchlean sequential` | The MLP `Linear(2, 3) → ReLU → Linear(3, 1)` as an `nn.Sequential`: its pure forward value, which `Sequential/MLP.lean` proves is `linear ∘ ReLU ∘ linear` at every scalar, then three SGD steps. |
| `IRAxisOps.lean` | `scripts/lake.sh exe torchlean ir_axis_ops` | Middle-axis softmax, LayerNorm, and concatenation as checked graphs of registered operators (`IR`), evaluated on CPU in the scalar type that `--arithmetic native\|ieee\|complex` selects. |
| `TorchIRPyTorch.lean` | `scripts/lake.sh exe torchlean torch_ir_pytorch --arch mlp > exported_model.py` | Exporting a lowered operator graph as a PyTorch module. |
| `GraphSemantics.lean` | `scripts/lake.sh exe torchlean graph_semantics` | One IR graph evaluated in executable binary32, its interval bounds, and the checker's soundness theorem. |
| `WidgetGallery.lean` | open in the Lean infoview | Widget commands on small examples: tensors, IR graphs, Float32 rounding, CROWN bounds, autograd tapes, training logs and gridworld policies. |
| `Muon.lean` | `scripts/lake.sh build TorchLeanExamples.DeepDives.Muon` | A certified Muon step, and the evidence the QR and Newton–Schulz backends need for one. |

## An example

The first section of `Muon.lean`, "A certificate with actual numbers", works through one step:

```text
                  [3/5]                       [2]
direction Q =     [4/5]       parameters P =   [3]

QᵀQ = [(3/5)² + (4/5)²] = [1]

                       [2 - (1/10)(3/5)]   [97/50]
P' = P - (1/10) Q =    [3 - (1/10)(4/5)] = [73/25]
```

A Muon step certificate is an ordinary Lean proof value: the chosen direction has orthonormal
columns, it is the direction the update used, and the updated state and parameters follow the
update rule. `hasExactColumnGram_direction` proves `QᵀQ = I`,
`not_hasExactColumnGram_column_one_one` that `(1, 1)ᵀ` fails it (its Gram matrix is `[2]`),
`fresh_buffer_eq_direction` that the fresh momentum buffer is `Q` (momentum is zero and the
gradient is `Q`), `step_certified` that the inputs meet `optim.Muon.ExactCertifiedStep` with no
backend assumption, and `updated_parameters_eq` that the parameters become `(97/50, 73/25)ᵀ`. The
identity backend works here only because this buffer is already a unit column.

For a general backend the caller supplies the evidence. `qr_hasExactColumnGram` takes positive QR
pivots for the fresh momentum buffer and gives `QᵀQ = I`. `newtonSchulz_hasApproxColumnGram` takes
an entrywise bound on `QᵀQ - I` for `optim.Muon.newtonSchulz`'s direction `Q`, which a choice of
iteration count does not prove by itself, and gives that bound and the trainer's step along
`√max(1, m/n)` times `Q`. Over ℝ, `optim.Muon.NewtonSchulz.residualChecked_success` gives the check
for a matrix with orthonormal columns when the square of `optim.Muon.NewtonSchulz.gain config n` is
within the tolerance of one. The proofs are over exact real numbers and say nothing about lower
loss, convergence, speed, or native/CUDA numerical agreement.

## Building and using them

The `TorchLeanExamples` library builds all of them together with the other examples:

```bash
scripts/lake.sh build TorchLeanExamples
```

The table gives each file's command, or the module to build and open in an editor. Reusable
algorithms live under `TorchLean/Tensor`, `TorchLean/NN`, `TorchLean/NN/IR` or `TorchLean/Verify`,
and a deep dive stays a small tour of that API.

## Documentation

Runtime code configures Muon through the trainer configuration `optim.muon {}`, Newton–Schulz on
matrix parameters, or through `optim.Optimizer.muon` with `(orthogonalizer := .custom backend)`.
[`TorchLean/NN/Optimizer`](../../TorchLean/NN/Optimizer/README.md) describes the optimizers:
`Update.lean` defines `optim.Muon.State`, `optim.Muon.init` and `optim.Muon.update`, `Muon.lean`
the Gram conditions, and `Muon/` the QR and Newton–Schulz backends and the step certificates. The
[Floats](Floats/README.md) and [Stability](Stability/README.md) READMEs describe their
subdirectories, and the [guide](https://lean-dojo.github.io/TorchLean/blueprint/) explains the
library these files use.

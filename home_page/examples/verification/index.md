---
title: Verification Bounds
---

Given a network $f\_\theta : \mathbb{R}^n \to \mathbb{R}^m$, an input region $\mathcal{X}$ and a
property $P$ of outputs, the verification problem is to establish
$\forall x \in \mathcal{X},\ P(f\_\theta(x))$. For local classification robustness, $\mathcal{X}$ is
a box around an input $x\_0$ and

$$
\forall x \in \mathcal{X},\quad f_\theta(x)_y - f_\theta(x)_j > 0 \quad \text{for all } j \neq y,
$$

where $y$ is the label of $x\_0$. This page computes output bounds over $\mathcal{X}$ with interval
bound propagation (IBP) and with CROWN, whose affine bounds keep more of the dependence of the
outputs on the inputs, and then checks certificates exported by other tools. The checkers differ in
what they establish: some recompute bounds, while others only check the consistency of supplied
bounds and witnesses.

<figure class="media-slab">
  <img src="{{ '/assets/media/examples/showcase/verification-bounds.png' | relative_url }}" alt="IBP and alpha-CROWN verification example"/>
  <figcaption>Figure 1. Interval bounds from IBP and the tighter bounds of alpha-CROWN for the same
  network and input region.</figcaption>
</figure>

## Problem setup

A verification query in TorchLean has four parts:

- a model, written in the same API used for training
- a lowered graph of registered operators (`TorchLean.IR.Graph`), whose nodes the verifier
  traverses by id
- an input box $\mathcal{X} \subseteq \mathbb{R}^n$, with a lower and an upper bound for every
  input coordinate
- an output property, usually the margin $f\_\theta(x)\_y - f\_\theta(x)\_j > 0$ against every other
  class $j$

The workflow is:

1. write or import a TorchLean model,
2. lower it to a graph of registered operators (`TorchLean.IR.Graph`),
3. attach an input box,
4. run a bound engine,
5. inspect or check the output bounds.

For a trained model, `trained.verify` (in `TorchLean/Verify/Trainer.lean`) keeps the model, the
input box, the output property and the bound pass together. Imported weights need to be attached
to a supported graph. External verifier leaves go through a separate artifact reader, which doesn't
recompute their bounds.

For a small MLP with two inputs, the box is the $\ell\_\infty$ ball of radius $\varepsilon = 0.1$
around $x\_0 = (0.5, 0.8)$, that is
$\mathcal{X} = [x\_0 - \varepsilon\mathbf{1}, x\_0 + \varepsilon\mathbf{1}]$. In the code,
`inputCenter` is $x\_0$ and `eps` is $\varepsilon$, and `FlatBox.linfBox` rounds both endpoints
outward. The definitions work over any scalar `α` with the
verifier's bound operations:

```lean
open CROWN

variable {α : Type} [Storage α] [Context α] [FromFloat α]
  [BoundOps α] [NonlinearBoundOps α] [Op.Capabilities α]

def inputBox : FlatBox α :=
  let inputCenter : Tensor α [2] := Tensor.map ofFloat ([0.5, 0.8] : Tensor Float [2])
  let eps : α := ofFloat 0.1
  FlatBox.linfBox inputCenter (Tensor.full [2] eps)
```

## Interval bound propagation

IBP assigns a lower and an upper bound to every node. A transformer for an operation is sound when
it encloses every output of the operation as its inputs range over their current boxes. For an
affine map of one variable,

$$
x \in [-1,2],
\qquad
y=3x+0.5
\quad\Longrightarrow\quad
y \in [3(-1)+0.5,\;3(2)+0.5]=[-2.5,6.5].
$$

ReLU is monotone, so its transformer is

$$
z \in [\ell,u]
\quad\Longrightarrow\quad
\operatorname{ReLU}(z) \in [\max(0,\ell),\max(0,u)].
$$

For a linear layer, the implementation bounds each coefficient-times-input product at both
endpoints and accumulates the lower and upper sums with directed rounding. With sound transformers,
every reachable activation lies in its box, but a box can also contain combinations of values that
no input produces. IBP is fast, local and easy to compose over graphs, which makes it a good first
verifier, but it loses the correlations between coordinates, which is why it can fail to certify a
true property.

The bound passes take the lowered graph with its payload (`IR.LoweredGraph`, which
`IR.lowerForward` returns for a model), whose input `0` takes the flattened `inputBox`. IBP
propagates the input box

$$[\mathtt{inputCenter}-\mathtt{eps},\mathtt{inputCenter}+\mathtt{eps}].$$

```lean
def ibpOutput (imported : IR.LoweredGraph α) : IO (FlatBox α) := do
  let ibp := CROWN.Op.IntervalTable.ibp imported.graph imported.payload inputBox
  IO.ofExcept (CROWN.BoundRun.outputBox imported.graph ibp.boxes)
```

IBP returns node-indexed `FlatBox` values, each storing a flattened dimension and lower and upper
tensors. A sound output enclosure with $\mathrm{lo}\_y > \max\_{j \neq y} \mathrm{hi}\_j$
establishes the label $y$ for every input in the box. The rounded CLI passes below compute candidate
enclosures, and applying this argument to them requires a soundness theorem covering the graph, the
parameters and the arithmetic. Their printed bounds alone don't supply that proof.

## Certifying a margin

For a classifier with two logits, certifying class $0$ against class $1$ means proving

$$
f_\theta(x)_0 - f_\theta(x)_1 > 0 \quad \text{for all } x \in \mathcal{X}.
$$

If IBP gives

$$
f_\theta(x)_0 \in [1.2,1.8],
\qquad
f_\theta(x)_1 \in [0.1,0.7],
$$

then the margin is at least $1.2-0.7=0.5$, and the box certifies the property. If instead IBP
gives

$$
f_\theta(x)_0 \in [0.8,1.4],
\qquad
f_\theta(x)_1 \in [0.2,1.0],
$$

then the lower bound on the margin is $0.8-1.0=-0.2$, and the property is undecided at the level
of IBP boxes. The model may still satisfy it, but this abstraction isn't tight enough for this
input box.

## CROWN

CROWN-style passes bound each node by affine functions of the input rather than by constants: a
node value $z(x)$ satisfies $a\_\ell^\top x + b\_\ell \le z(x) \le a\_u^\top x + b\_u$ on
$\mathcal{X}$, which keeps more of the correlation between coordinates than an interval does.

CROWN still uses IBP intervals, because the nonlinear relaxations need pre-activation ranges.
Forward CROWN stores affine lower and upper forms for nodes with respect to the chosen input node.
Backward CROWN starts from one scalar objective, such as $f\_\theta(x)\_0 - f\_\theta(x)\_1$, and
propagates it back to a bound over the input box.

For ReLU, the affine relaxation depends on the pre-activation interval $[\ell, u]$:

- if $\ell \ge 0$, ReLU is the identity
- if $u \le 0$, ReLU is zero
- if $\ell < 0 < u$, CROWN uses a sound linear envelope

The lowered graph gives a CROWN output box directly. The request runs the backward pass on every
backend (interval coefficients swept from the output to the input with outward rounding), and a
node without an affine transfer keeps its IBP enclosure:

```lean
def crownOutput (imported : IR.LoweredGraph α) : IO (FlatBox α) :=
  IO.ofExcept (CROWN.Op.outputBoxCROWN? imported.graph imported.payload inputBox)
```

The result is another `FlatBox` for the output node, and it need not improve on IBP. The forward
α-CROWN pass `TorchLean.CROWN.Op.outputBoxAlphaCROWN?` on `imported.graph` runs at an ordered field
whose context is exact (`LawfulContext α`), and the verification API's `alphaCROWN` algorithm,
which does not ask for one, runs `outputBoxCROWN?` at every scalar. When the intermediate objects
are needed, `TorchLean.CROWN.Op.crownBoxes` on `imported.graph` returns the box of every node from
full CROWN, and `TorchLean.CROWN.Op.runCROWN` on `imported.graph` returns nodewise affine bounds,
not only the output box.

For a margin, the backward pass bounds one scalar objective $c^\top f\_\theta(x)$, here with
$c = (1, -1, 0)$ for a network with three outputs, so the verifier pushes a single objective
backward through the graph instead of bounding every output separately:

```lean
def margin (imported : IR.LoweredGraph α) : IO α := do
  let ibp := CROWN.Op.IntervalTable.ibp imported.graph imported.payload inputBox
  let objV : Tensor α [3] := Tensor.map ofFloat ([1.0, -1.0, 0.0] : Tensor Float [3])
  let obj : CROWN.FlatTensor α := ⟨3, objV⟩
  let objectiveBox ← IO.ofExcept (CROWN.Op.backwardObjectiveBox? ibp obj)
  pure (Tensor.getAtOrZero objectiveBox.lo [0])
```

`margin` is the reported candidate lower bound on $f\_\theta(x)\_0 - f\_\theta(x)\_1$ over the input
box. Its semantic guarantee has the same soundness obligations as the output enclosure above.

`backwardObjectiveBox?` reads the affine context of the graph's input `0` and output node, so the
caller does not build that context by hand. It takes the interval table as an
`Op.IntervalTable`, which only IBP from the input box (`IntervalTable.ibp`) or full CROWN over
such a table (`IntervalTable.crown`) builds, so its soundness theorem needs no premise on the
table. That theorem, `backwardObjectiveBox?_of_run` in `TorchLean/Verify/CROWN/Op/BackwardRun.lean`,
states, at scalars with lawful nonlinear bound operations (`LawfulNonlinearBoundOps α`), that the
returned box encloses $c^\top f\_\theta(x)$ for a successful real run of the graph whose payload
holds the reals of the rounded constants and whose input `0` lies in the input box.

The model, the graph, the bounds and the certificate checks all refer to the same node ids and
tensor shapes.

## Tensor shapes in the bound passes

Flattening a tensor into a box doesn't discard its graph shape. Matrix products promote vector
operands and broadcast compatible leading batch axes: `[2]` times `[2,3]` gives `[3]`, while
`[2,1,2,2]` times `[1,3,2,2]` gives `[2,3,2,2]` (the contraction dimensions must match). IR
evaluation, IBP and CROWN share this shape contract. The backward pass bounds a binary product by
McCormick planes of its operand boxes, and that relaxation can lose correlations even when the
shape is supported.

Concatenation accepts any valid axis and at least two parents, including empty dimensions and
repeated parent ids. Dimensions off the selected axis must match. The backward pass splits
coefficients by parent occurrence and adds the contributions when a parent appears more than once.

Convolution transfers accept groups, dilation, asymmetric padding and arbitrary leading batch
dimensions, with the configuration and payload checked together. A convolution node in PyTorch's
layout reads its kernel as `(outC, inC / groups, k...)`, keeping for each output channel the input
channels of its group. The backward pass sends coefficients through a convolution by the transposed
convolution, so it builds no dense matrix over the flattened coordinates.

LayerNorm normalizes the whole suffix beginning at its chosen axis. On `[2,2,2]`, axis one means
two independent rows with normalized shape `[2,2]` (flattening all eight entries into one row would
compute a different function). LayerNorm's scale and bias must have that exact suffix shape.
Softmax value bounds likewise use the selected axis: an extent of one gives `[1,1]`, while other
extents use `[0,1]`.

These rules describe executable bound propagation. For the rounded pass, the soundness theorem
`TorchLean.CROWN.Op.Directed.encloses_of_run` covers every operator the pass boxes at scalars
with lawful endpoint operations, but it doesn't discharge the rounded-execution assumptions of a
native run.

## Running the examples

The TorchLean examples:

```bash
scripts/lake.sh exe verify -- torchlean-ibp
scripts/lake.sh exe verify -- torchlean-transformer-ibp
scripts/lake.sh exe verify -- torchlean-crown-ops
scripts/lake.sh exe verify -- torchlean-mlp-workflow
scripts/lake.sh exe verify -- camera-box3d-cert
```

`torchlean-ibp` is the smallest graph-bound check: it lowers a TorchLean model, attaches an input
box and propagates interval bounds to the output. `torchlean-transformer-ibp` applies attention and
LayerNorm, then bounds their MSE against a fixed target. With `--with-crown` it also requests CROWN
output bounds and objective-dependent backward CROWN bounds on the loss. `torchlean-crown-ops` uses
the same graph style but adds forward and backward CROWN-style affine passes over softmax and
MSE-loss operations. `torchlean-mlp-workflow` trains a classifier and then checks robustness with
`trained.verify`, which runs CROWN (`outputBoxCROWN?`) on the resulting graph from the requested
input box. These commands take the same `--arithmetic native|ieee` flag as the other examples.

`vnncomp-mnistfc` runs a compact VNN-COMP-style fully connected MNIST network and property.
`camera-box3d-cert` checks a camera projection certificate for a supplied finite point set by
recomputing its projections and the claimed 2D envelope, expanded by the artifact's nonnegative
tolerance. Eight cuboid corners are one choice of point set.

The MNIST runner labels its result `numerically_refuted`, not `safe`. It uses outward-widened host
`Float` operations to refute the unsafe output region, and that executable result is not itself a
Lean theorem about real-valued network semantics.

The MNIST workflow needs externally prepared weights and suite files, which aren't bundled. After
preparing the JSON artifacts that
[`TorchLeanExamples.Verification.VNNComp.MNISTFC`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/VNNComp/MNISTFC.lean)
reads from `_external/vnncomp/mnist_fc/`, run:

```bash
scripts/lake.sh exe verify -- vnncomp-mnistfc \
  --weights=_external/vnncomp/mnist_fc/model_weights.json \
  --suite=_external/vnncomp/mnist_fc/suite.json
```

The native CROWN example prints softmax bounds, an MSE-loss bound, a margin lower bound and the
backward objective bound. The values depend on the dtype and runtime flags, and the output has this
form:

```text
[IBP] p lo = ...
[IBP] p hi = ...
[CROWN] p lo = ...
[CROWN] p hi = ...
[CROWN-backward] margin lo = ...
[CROWN-backward] margin hi = ...
```

The bundled alpha-beta-CROWN-style leaf artifact is checked with:

```bash
scripts/lake.sh exe verify -- abcrown-leaf
```

and the bundled IBP certificate with:

```bash
scripts/lake.sh exe verify -- ibp-cert
```

`ibp-cert` is the check to run after changing certificate parsing or bound-replay utilities. Its
bundled certificate is for a 3 → 4 → 2 ReLU MLP, and Lean accepts it only when the serialized
bounds enclose the bounds it recomputes. The fixture tests the checker format and the replay
predicate, and it doesn't cover every possible IBP producer.

The fast non-interactive checker suite:

```bash
scripts/lake.sh exe verify -- all
```

## External artifacts

The alpha-beta-CROWN leaf checker is a consistency checker for a declared leaf artifact. Vanilla
alpha-beta-CROWN doesn't emit TorchLean's JSON schema. Instead, an external verifier exposes or
dumps terminal leaf data, TorchLean's exporter converts that data to `abcrown_leaf_artifact_v0_1`,
and Lean checks the represented part of the artifact: box nesting, coverage of the root box by the
leaves, compatible tensor dimensions and the witness lower-bound test. The checker doesn't
recompute the lower bounds.

The checker therefore relies on the producer for the correctness of the supplied lower bounds, and
it can't establish whether the JSON faithfully records the external verifier's output.

The witness selects one output coordinate, and the checker requires its lower bound to exceed the
corresponding unsafe threshold. Mismatched dimensions and out-of-range witness indices are
rejected. The checker is `TorchLean.Verify.Certificate.AbCROWNLeaf`, with its shared verification
utilities.

The small bundled certificate is also the checker's default input:

```bash
scripts/lake.sh exe verify -- abcrown-leaf \
  TorchLeanExamples/Verification/AbCROWN/sample_abcrown_leaf_artifact_v0_1.json
```

```text
[artifact] Checked 1 leaves: ok=1, bad=0
[artifact] consistent: the leaves cover the root and every leaf clears its threshold.
[artifact] The lower bounds are the producer's claims; TorchLean did not recompute them.
```

The TorchLean exporter creates that schema from a raw terminal-domain dump:

```bash
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input TorchLeanExamples/Verification/AbCROWN/example_raw_leaf_dump.json \
  --out _external/abcrown/leaf_artifact.json \
  --check
```

`ABCROWN_ARTIFACT_OUT` is the exporter hook on the TorchLean side. A small wrapper or an
instrumented external verifier uses it to write the schema that Lean checks. The external search
owns the branch-and-bound run, while TorchLean owns the exported artifact schema and the local
witness predicate replayed by the checker.

## What each result establishes

- IBP and CROWN commands lower a TorchLean model, attach an input box, propagate bounds over the
  supported graph operations and report the resulting margin predicate.
- `ibp-cert` replays a stored IBP bound for a small 3-4-2 ReLU MLP. It is a regression fixture
  for the checker API and an example of the finite objects Lean can reload.
- $\alpha,\beta$-CROWN-style leaf artifacts carry one terminal external-verifier claim into Lean.
  The checker validates the schema, box nesting and root coverage, tensor dimensions, and the
  witness lower-bound comparison represented in that artifact.
- VNN-COMP-style examples show how a benchmark network and property can enter TorchLean while the
  benchmark runner remains an external producer.
- PINN, ODE, spline and geometry examples use the same pattern outside image classification: a
  producer exports an artifact, and Lean recomputes the residual, enclosure, interval or projection
  predicate being checked.

When a command succeeds, the precise statement names the object and the predicate it checked: for
example, that Lean accepted the `abcrown_leaf_artifact_v0_1` witness predicate for a particular
JSON file, or that the TorchLean graph IBP pass reported a margin for the stated input box and
arithmetic, rather than only that a verifier ran.

## Source files

- TorchLean-native graph and IBP entry point:
  [`TorchLeanExamples/Verification/IBPWorkflow.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/IBPWorkflow.lean)
- CROWN operation entry point:
  [`TorchLeanExamples/Verification/CROWNOpsWorkflow.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/CROWNOpsWorkflow.lean)
- $\alpha,\beta$-CROWN-style leaf artifact checker:
  [`TorchLean.Verify.Certificate.AbCROWNLeaf`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/Certificate/AbCROWNLeaf.lean)
- VNN-COMP-style MNIST entry point:
  [`TorchLeanExamples.Verification.VNNComp.MNISTFC`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/VNNComp/MNISTFC.lean)
- 3D geometry certificate checker:
  [`TorchLeanExamples/Verification/Geometry3D`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/Geometry3D/)
- Verification guide chapter:
  [Neural Network Verification]({{ '/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/' | relative_url }})

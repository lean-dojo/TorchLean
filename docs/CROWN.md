# Bound propagation

We use interval and affine bounds to enclose the outputs of a network over a region of inputs. See
the [worked example](../TorchLean/Verify/CROWN/README.md).

File names that do not start with `TorchLean/` are relative to `TorchLean/Verify/CROWN`.

## Mathematical setting

Let `G` be a graph of registered operators with a designated input node, and let `v_k(x)` be the
flat value of node `k` in a successful real run of `G` at the input `x`. The input ranges over a box
`𝒳 = {x : l ≤ x ≤ u}`, ordered coordinatewise. For a node `k`, a bound pass computes either a box
`[ℓ_k, υ_k]` or a pair of affine forms in the input, such that for every `x ∈ 𝒳`

```text
ℓ_k ≤ v_k(x) ≤ υ_k        or        A_L x + c_L ≤ v_k(x) ≤ A_U x + c_U.
```

A verification property is a predicate on node values, and a bound pass establishes it from these
bounds. For logits `v(x)` and an intended class `y`, local classification robustness on `𝒳` is
`∀ x ∈ 𝒳, v(x)_y - v(x)_j > 0` for every `j ≠ y`, and it follows from a positive lower bound on each
objective `(e_y - e_j)ᵀ v(x)`. The backward pass bounds such a matrix objective `C v_k(x)` directly
(`Op.affineBounds?`, `Op.backwardObjectiveBox?`).

**Interval bound propagation.** IBP (Gowal et al. 2018) computes the box of a node from the boxes of
its inputs. For an affine layer `z = W x + b` on the box `[l, u]`,

```text
z_i ∈ [ Σ_j min(W_ij l_j, W_ij u_j) + b_i ,  Σ_j max(W_ij l_j, W_ij u_j) + b_i ],
```

which over `ℝ` is `[W⁺ l + W⁻ u + b, W⁺ u + W⁻ l + b]` with `W⁺ = max(W, 0)` and `W⁻ = min(W, 0)`
entrywise (`IBP.matPos`, `IBP.matNeg`). `IBP.linear` computes the endpoint products, the lower ones
rounded down and the upper ones rounded up by the endpoint operations of `BoundOps`, and sums them
in the same directions. The transfers of the other operators are listed under
[Tensor geometry](#tensor-geometry) and [`Op/` modules](#op-modules).

**Backward CROWN.** For one objective row `c` at node `k`, the backward pass (the backward mode of
Xu et al. 2020, Sec. 3.1) sweeps the graph in decreasing node order with an interval coefficient
`λ_j` per node and a two-sided constant, starting from `λ_k = c`. Each rule trades a node's
coefficient for coefficients of its inputs and a constant. Over `ℝ`, at `z = W x + b` with constant
`W` and `b`, the coefficient `λ_z` becomes `Wᵀ λ_z` at `x` and adds `λ_zᵀ b` to the constant. At the
input the sweep ends with an affine form `aᵀ x + d`, whose minimum over `𝒳` is `a⁺ᵀ l + a⁻ᵀ u + d`
and whose maximum is `a⁺ᵀ u + a⁻ᵀ l + d` (`AffineBounds.evalOnBox`). In a product `x·y` with a point
operand, the scaled coefficient passes to the other operand. Otherwise a term whose coefficient has
one sign is replaced by a McCormick plane of the operand boxes (Shi et al. 2020, after McCormick
1976): the lower plane `ly·x + lx·y - lx·ly` or the upper plane `uy·x + lx·y - lx·uy`, chosen by
direction and sign. A term whose coefficient interval contains both signs is bounded by the product
of the operand boxes. A ReLU term `relu(x)` with `x ∈ [l, u]` passes its coefficient to `x` when
`l ≥ 0` and adds nothing when `u ≤ 0`. Otherwise a coefficient of one sign takes, by direction and
sign, the chord `s x + t` above ReLU, with `s = u / (u - l)` and the bias `t` that keeps the line on
or above ReLU at `l` and at `u`, rounded up (`ReLU.chordUpper`), or the line `α x` below it, with
CROWN's adaptive slope `α`, `1` when `u > -l` and `0` otherwise (Zhang et al. 2018, Sec. 3.2). A
coefficient interval with both signs bounds the term by `[0, u]`. A layer norm, a softmax, a
constant and every other operator without a coefficient rule, apart from those that end the sweep
(gather, scatter, pad, flip, contraction, log-softmax, the cumulative and sorting operators and
custom operators), discharge their coefficient against the node's interval box: the term `λ_jᵀ v_j`
is replaced by its bound over `[ℓ_j, υ_j]`. `Op.outputBoxCROWN?` is the combination that Xu et al.
call IBP+Backward: `Op.runIBP` gives every intermediate box, and one query runs at the output.
Coefficients and constants are rounded outward through `BoundOps`.

**Forward α-CROWN.** The forward pass (Xu et al. 2020, Algorithm 1, with the ReLU lines of α-CROWN,
Xu et al. 2021) gives each node affine lower and upper forms in the input from the forms of its
inputs. A ReLU reads its pre-activation box `[l, u]` from the interval table. Its lower line
`ReLU.alphaRelaxLowerScalar` is `α x` with a slope `α ∈ [0, 1]` when `l ≤ 0 < u`. Its upper line is
the triangle relaxation `ReLU.relaxUpperScalar`. Both are the identity when `l > 0` and zero when
`u ≤ 0`, and otherwise the upper line is the chord through `(l, 0)` and `(u, u)`, `s (x - l)` with
`s = u / (u - l)`. `ReLU.relaxUpperScalar_sound` proves the upper line over `ℝ`. A ReLU phase that
the interval box proves fixes a neuron's relaxation instead. A certificate supplies the slopes, a
ReLU whose slopes are not a vector of its width in `[0, 1]` gets no forms (`ReLU.slopes?`), and
`Op.runAlphaCROWN` takes CROWN's adaptive slope `ReLU.defaultAlphaVector`, `1` when `u > -l` and `0`
otherwise. TorchLean does not optimize the slopes. The forward rules reassociate the scalar's own
arithmetic, so the pass runs only at an ordered field with `LawfulContext α`.

**Soundness.** Each pass has an enclosure theorem about successful real runs of the graph:
`Op.Directed.encloses_of_run` for interval propagation and
`CROWN.BoundRun.outputBox_encloses_of_run` (with its siblings) for the backward queries, both at
every scalar with lawful endpoint operations, and `Op.Alpha.encloses_of_run` for the forward pass at
`ℝ`. Their premises are that the seed boxes or the interval table enclose the run, for the rounded
passes that the payload of the real run holds the reals of the rounded constants, and for the
forward pass that the designated input's value is the input point. A bound therefore holds at every
input of the box for the graph it was computed on. It says nothing about a source model that no
theorem relates to that graph, or about a native execution. The theorems and their premises are
listed file by file under [`Op/` modules](#op-modules).

## Files

The root module `TorchLean.Verify.CROWN` (`TorchLean/Verify/CROWN.lean`) holds
interval boxes (`Box`) and the evaluation of an affine form `W x + b` on a box
(`TorchLean.Linear.evalOnBox`). It also holds `IBP.linear`, the interval rule for a linear layer
(endpoint products, no sign split), and the `IBP.matPos`/`IBP.matNeg` weight decomposition that
the CROWN linear rule (`AffineBounds.linear`) uses.

1. `FlatBox.lean` and `FlatBox/`: `FlatBox`, the interval container over flattened tensor values,
   and the machinery shared by both graph forms but independent of the IR.
   `FlatBox/Transfer.lean` has the interval transfers on flat boxes, with their directed and real
   enclosure lemmas in `FlatBox/Directed.lean` and `FlatBox/Real.lean`. `Flatten.lean` flattens
   shaped values, `Matmul.lean` holds the interval matrix product, and `Concat.lean` holds
   concatenation as the concat layout reads it. `Conv.lean` is the interval convolution of weights
   in PyTorch's grouped layout `(outC, inC / groups, k...)`, and `Affine.lean` and `Backward.lean`
   hold the affine bounds of flattened values and the directed backward coefficient state.
   `Affine/Real.lean` and `Backward/Real.lean` read those at real values for the α-CROWN and
   backward proofs. `Enclosure.lean` holds layout, dimension and enclosure lemmas. `Softplus.lean`
   bounds softplus over the reals, and `Refinement.lean` proves that subdividing a box loses no
   point. `Validity.lean` proves that over `ℝ` interval addition, subtraction, ReLU and the linear
   rules keep boxes valid (`lo ≤ hi` at every coordinate).
2. `BoundOps.lean` and `BoundOps/`: the endpoint interfaces `BoundOps` and `NonlinearBoundOps`
   with the host `Float` and `Float32` instances, and their real-number laws
   (`BoundOps/Lawful.lean`). `BoundOps/Interval.lean` holds real interval arithmetic and
   interpreted directed-endpoint laws, including the four-corner product bound reused from
   FloatLib, the exact real `LawfulNonlinearBoundOps` instance, and `BoundOps.outward` with its
   lawful and nonlinear companions, which round exact real results outward with a FloatLib
   rounder. `BoundOps/Rounded.lean` holds the instances of the rounded reals `Rounded format`
   of every binary format, and `BoundOps/Binary32.lean` those of FloatLib's executable binary32
   arithmetic.
3. `MLP.lean` and `MLP/`: interval bounds `MLP.boundIBP l1 l2` of the library two-layer ReLU MLP
   `MLP.forward l1 l2` on vectors. `MLP.boundIBP_sound` proves the interval bound sound over `ℝ`.
   `MLP/Distillation.lean` holds the real-valued IBP check that a student two-layer MLP stays
   within `eps` of its teacher on an input box, with its soundness theorem.
4. `Graph.lean`: the lower and upper affine forms between vectors of fixed lengths
   (`AffineBounds`) and their evaluation on a box, the same forms packed with both lengths for the
   CROWN passes (`FlatAffineBounds`), and the `ℓ∞` input box around a tensor
   (`FlatBox.linfBox`).
5. `Conv.lean` and `Conv/`: the CROWN-IBP box of arbitrary-dimensional convolution in PyTorch's
   layout (`IBP.conv`), with the real box facts of its enclosure proof in `Conv/Enclosure.lean` and
   the exact flattened affine map of convolution in `Conv/Affine.lean`.
6. `LayerNorm/`: directed LayerNorm arithmetic (`LayerNorm/Directed.lean`), the LayerNorm value
   enclosure (`LayerNorm/Enclosure.lean`), and the rowwise LayerNorm derivative bounds
   (`LayerNorm/Derivatives.lean`) with their enclosure proof
   (`LayerNorm/DerivativeEnclosure.lean`).
7. `Activation.lean` and `Activation/`: the canonical executable ReLU relaxations and elementwise
   interval maps used by the CROWN passes, kept apart from heavier proof imports.
   `Activation/ReLU.lean` proves the scalar ReLU upper relaxation, and `Activation/IBP.lean` the
   monotonicity and Lipschitz facts behind the nonlinear IBP transfers.
8. `Op.lean` and `Op/`: the passes over graphs of registered operators (interval propagation,
   backward CROWN and forward α-CROWN), the IBP certificate, and their soundness theorems, listed
   file by file in [`Op/` modules](#op-modules).
9. `Arithmetic.lean`: `withArithmetic`, which runs a bound computation under native `Float32` or
   the bit-level `ExecFloat.Binary 8 23` and rejects complex arithmetic.
10. `Widget.lean`: the infoview panels `#crown_view` and `#bounds_tightness_view`.

## Scope of a claim

The code under `TorchLean/Verify/CROWN` does three things:

- it represents bounds and affine relaxations,
- it computes or checks transfer rules over the supported operators,
- it proves that accepted bounds imply a semantic property of the graph or model.

Theorem coverage differs between passes. The proof files name the fragments with Lean support.
Outside them, the executable workflows and JSON checkers are diagnostics or artifact checks. A
claim should cite the strongest support available: a runtime report, a checked certificate, a
transfer-rule assumption or a theorem.

Support depends on the IR operation, tensor geometry, parameter payload and scalar backend, and a
model that builds or lowers may get no box from a pass. The guide's page [Neural Network
Verification][guide] states the theorem fragments and their premises. Runtime support is broader.

The same graph supports several levels of claim, and a claim should say which one it makes.

| Claim | Evidence to cite |
| --- | --- |
| A bound pass ran | the runtime command, graph and output ids, input box and printed bound |
| An artifact is accepted | the checker module, schema, artifact path and recomputed predicate |
| A certificate is sound | the `Op/` soundness theorem, graph semantics and checked hypotheses |
| An external verifier found the leaf | the external producer and the Lean-checked leaf artifact |
| A finite-precision bound is used | the scalar format and the caller's numerical correspondence |

For the checked exact-real result on finite binary32 artifacts, see
[certificate acceptance](#certificate-acceptance) below.

An alpha-beta-CROWN leaf artifact, for example, holds a root box and the exported terminal leaves
of a branch-and-bound run, each with its box, lower bounds, thresholds and an optional witness
index and margin. A claim about the network also needs provenance for the external run that
produced the leaves.

## Bound passes on operator graphs

The passes run on graphs of registered operators (`IR.Graph`). A lowered model reaches them as the
lowered graph that `IR.lowerForward` returns (`IR.LoweredGraph`), and a loaded artifact of format
`torchlean.ir` as the graph of its program (`Program.graph?`, with the payload `Payload.graph`) when
every step is an operator node at one scalar. A bound on a lowered graph covers the graph that
`IR.recordForward` records (`IR.lowerForward_eq_ok`). No theorem relates it to the model's
pure meaning `nn.Sequential.forwardState` at `Id`, so it certifies the recorded graph, not the
source model. A typical workflow builds or imports a graph, attaches an input box, computes the IBP
box of every node and then propagates affine forms for a chosen output or objective. `Op/Exec.lean`
and `Op/ExecCROWN.lean` hold the transfer rules, and the proof files say which rules have soundness
theorems and under which assumptions.

### Tensor geometry

The graph stores tensor shapes, while its boxes and affine coefficients use flat coordinates. The
shape decides which coordinates take part in each operation:

| Operation | Executable transfer contract |
| --- | --- |
| `cat dim` | Any valid dimension, at least one parent, and matching dimensions off `dim`. |
| Binary matmul | Broadcastable leading axes, vector promotion, and matching inner dimensions. |
| Convolution | Checked groups, dilation, stride, asymmetric padding, and leading batch axes. |
| `reduce .sum`, `mean` | Any valid dimensions, in any order, with or without `keepdim`. |
| Average pooling | Any window: kernel, stride, padding, dilation and ceil mode on every axis. |
| `batchNorm dim` | Running statistics, a valid channel dimension, and matching parameter lengths. |
| `layerNorm` | Any trailing axes, scale and bias of their shape, and any lead. |
| `softmax dim` value range | Any valid dimension, with or without a hard mask. |
| Elementwise interval maps | Preserve arbitrary shapes, including scalar and empty shapes. |

A sum adds each fiber that `Shape.reduceSource` reads in row-major order by directed additions
(`Op.reduceSumBounds`, enclosed by `Op.Directed.reduceSumBounds_encloses`), and an empty fiber sums
to `[0, 0]`. A mean, like average pooling, also encloses the count before dividing, and divides an
empty fiber by one. Average pooling divides by the number of window cells in the padded input under
`countIncludePad` and in the input otherwise. BatchNorm keeps the input shape and propagates
intervals through stabilization, square root, normalization, scale and bias. It returns no bound
when it can't establish finite arithmetic or a positive denominator. Softmax gives `[0,0]` at an
entry the mask blocks, `[1,1]` at the one allowed entry of its fiber along `dim` (every entry when
the dimension has extent one and there is no mask) and `[0,1]` otherwise, by
`Op.Directed.softmax_encloses`. `Op.Directed.encloses_of_run` covers each of these transfers.

Concatenation keeps parent order, including empty dimensions and repeated parent ids. Values,
interval endpoints and affine rows follow the same coordinate map. Backward propagation splits the
output coefficients along that map and accumulates every occurrence of a repeated parent, so for
`cat(x, x)` both coefficient slices contribute to `x`. The shared interval rule (`Op.shared?`)
places its inputs' boxes by the same layout (`Op.catLayout`), and `Op.flat_cat`
(`Op/RunValues.lean`) proves that a concatenation's flat value is the flat concatenation of its
inputs' flat values over that layout.

For matrix multiplication, the leading axes broadcast before the final two axes contract.
For example, `[1,4,5]` times `[2,5,6]` produces `[2,4,6]`. A vector is promoted for the
contraction and its introduced axis is removed afterward: `[5]` times `[2,5,6]` produces
`[2,6]`, while `[5]` times `[5]` produces a scalar.
The backward pass bounds a binary product by McCormick planes of its operand boxes where the
coefficient has one sign and by their interval product otherwise, so this relaxation can lose
correlations.

`layerNorm` normalizes its trailing axes: on `[2,2,2]` over the last axis it normalizes four rows
of two coordinates, with scale and bias of shape `[2]`, and over the last two axes two rows of four,
with scale and bias of shape `[2,2]`. An empty lead, as in `[0,2,2]`, gives the empty box, and
otherwise the normalized axes must hold at least one coordinate. The elementwise maps in `CROWN.IBP`
(`mapMinmax`, which sigmoid and tanh use, and `midpoint`, which sine and cosine use) apply the same
scalar formula at every coordinate and keep the input shape.

### Convolution and LayerNorm

A convolution node (`Op.conv`) in any layout is bounded in PyTorch's layout: its input box and
kernel are permuted into the order of the positions of its dimension numbers, and the result is
permuted back (`Op.permuteBox?`, `Tensor.convBias_atPositions` in
`TorchLean/Tensor/ConvLayout.lean`). In PyTorch's layout the kernel reads
`(outC, inC / groups, k...)`, which keeps for each output channel the input channels of its group.
Its interval box (`Op.convBox?`, through `Op.channelsFirstConvBox?`) runs the flat-box transfer
`FlatBox.conv?` on that kernel, and the backward pass sends coefficients through a convolution by
the transposed convolution over the same configuration (`CROWN.Op.convBackward?_sound`), so neither
builds a dense matrix. General shape support is not a memory or speed guarantee. The derivative and
adjoint of convolution are those of `Op.conv` (`Tensor.convCLM`, `Tensor.conv_eq_sum`,
`Tensor.inner_conv_eq_inner_convBackwardInput` and `HasPullbackAt.conv` in
`TorchLean/NN/Op/Conv.lean`), and its rounding error at every IEEE format is
`Roundoff.conv_mixedError`. At any geometry, valid or not, the real convolution `Tensor.convWith`
in the left fold is the bilinear map `Tensor.convWithCLM`, and the derivative of
`Conv.forwardWith` in its input, with the kernel and bias fixed, sends a variation to the same
convolution of it with zero bias (`Conv.fderiv_forwardWith_input`).

In `Conv/Affine.lean`,
`Conv.contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith` proves that the matrix
of a convolution (`Conv.linearMatrix`), with one row per output scalar and one column per input
scalar, applied to the flattened input, plus the broadcast bias (`Conv.flatBiasBroadcast`), equals
the flattened `Conv.forwardWith` with the entry of the left fold over real tensors. It covers
grouped channels, dilation, asymmetric padding and a batch axis of any extent, at any geometry.
By the affine law of `Tensor.mapLeading`
(`Tensor.contract_blockDiag_add_tile_eq_reshape_mapLeading` in
`TorchLean/Tensor/LinearAlgebra/BlockDiag.lean`), the convolution of every slice over any leading
shape has the block-diagonal matrix with that matrix in every block and the broadcast bias tiled
over the leading shape:
`Conv.contract_blockDiag_linearMatrix_add_tile_flatBiasBroadcast_eq_reshape_mapLeading_forwardWith`.
Graph execution validates the configuration separately, and rounded execution needs its own
numerical correspondence.

`FlatBox/Conv.lean` proves enclosure for the directed convolution's channel and kernel
folds over real endpoints: at any geometry, valid or not, the box of `IBP.conv` contains
`Conv.forwardWith` with the entry of the left fold, the real convolution `Tensor.convWith` plus the
broadcast bias (`IBP.conv_sound_forwardWith`, `FlatBox.conv?_encloses_forwardWith`). At a valid
geometry that is `Conv.forward`, the forward value of `Op.conv` in PyTorch's layout
(`IBP.conv_sound`, `FlatBox.conv?_encloses`). On graphs of
registered operators, `Op.Directed.encloses_conv` proves that the convolution box encloses the
real convolution at the reals of the rounded kernel and bias, at every lawful scalar and so at
`ℝ`, through `Op.conv?_of_channelsFirstConvBox?` (`Op/Conv.lean`) in PyTorch's layout and
`Op.Directed.permuteBox?_encloses` for the permutations. Convolution is part of the
certificate's soundness (`Op.encloses_of_certFixpoint`) and of `Op.Directed.encloses_of_run`.

`LayerNorm/Enclosure.lean` proves that LayerNorm's directed row sequence, including the
directed sum and count of the mean, encloses `Tensor.layerNorm` under the endpoint and nonlinear
operation laws, with zero and one interpreted exactly.

### Endpoint arithmetic

`BoundOps` holds the executable lower and upper operations, and `LawfulBoundOps` reads their
endpoints as real numbers and proves each lower result below the exact operation and each upper
result above it. An enclosure lemma needs both, since executable operations alone prove nothing.
`NonlinearBoundOps` holds interval transfers for division, square root, transcendental functions,
bounded activations and layer normalization. A backend returns `none` when it has no justified
enclosure, and the graph pass then leaves that node unresolved and puts no host-library value in
its place. `LawfulNonlinearBoundOps` proves that every successful nonlinear transfer encloses the
real operation and that a returned layer-normalization bound `layerNormAbsBound n` is at least
`Real.sqrt n`.

`LawfulBoundOps` also interprets the context's `max` and `min`, and its IEEE `Context.maximum` and
`Context.minimum`, as the real maximum and minimum. The interval rules select endpoints with
`Context.minimum` and `Context.maximum`, which keep a NaN, and the graph pass gives a node no box
when an endpoint of its box is a NaN.

The instances differ in what they can bound:

- `ℝ`: exact arithmetic, with `LawfulBoundOps` holding by definition (`instLawfulBoundOpsReal`).
- `ℚ`: the scoped exact instance and its laws in `TorchLean.Verify.Certificate.Rational`
  (`instLawfulBoundOpsRat`).
- `Rounded format` (`BoundOps/Rounded.lean`): exact real results rounded outward to the grid of
  `format` (`BoundOps.outward` at the format's rounder), with proved `LawfulBoundOps` and
  `LawfulNonlinearBoundOps` instances. It is a noncomputable proof model with an unbounded
  exponent, so it has no overflow, infinities or NaNs.
- FloatLib binary32 (`ExecFloat.Binary 8 23`, `BoundOps/Binary32.lean`): endpoint
  operations from FloatLib's arithmetic, rounded down and up (`BoundOps.configured`, for any
  configured IEEE format). Division, `exp`, `log`, square root, sine and cosine get FloatLib's
  rational enclosure of the whole image, rounded outward (`NonlinearBoundOps.rational`, for any
  format with an outward rounding into `ℚ`), and sigmoid and tanh get their codomain bounds. A
  reversed box, NaN, infinity, division through zero, `log` or square root outside its domain,
  and overflow give `none`. `NonlinearBoundOps.rational_encloses` proves once, for every such
  format, that every successful result contains the real image of its input interval under the
  finite decoding `Interval.ContainsReal`. The carrier holds NaNs and infinities, so it has no
  global `LawfulBoundOps` instance.
- host `Float` and `Float32`: each basic operation, division of a finite interval by a finite
  interval that avoids zero and square root widened by one adjacent value, and `none` for `exp` and
  `log`. `Float` gives sigmoid, tanh, sine and cosine their codomain bounds, and `Float32` gives
  sine and cosine theirs and no layer-normalization bound. Neither has a `LawfulBoundOps`
  instance.

`Op.runIBP` records an unavailable transfer as `none`, and an output query fails when its requested
box is missing. The `native` CLI backend runs at `Float32`, which has no box for `exp` or `log`.
The `ieee` backend runs at FloatLib binary32 and bounds both, apart from the `none` cases above.
Softmax can use the coarse coordinate ranges of the geometry table on either backend. The `native`
backend also leaves sigmoid and tanh unresolved, and the `ieee` backend bounds sigmoid by `[0, 1]`
and tanh by `[-1, 1]`, their global codomain bounds.

### The backward pass and the soundness theorems

`Op.outputBoxCROWN?` runs the backward pass on every backend. At a node without a coefficient
rule, such as layer norm, softmax or MSE loss, the pass bounds its active objective against
the node's IBP box and propagates no coefficients to the parents. Binary products take their
McCormick planes and ReLU its CROWN lines. A CROWN result need not tighten IBP. The soundness
theorems of the passes are in `Op/`: `Op.Directed.encloses_of_run` for interval propagation at any
scalar with lawful endpoint operations, `CROWN.BoundRun.outputBox_encloses_of_run` and its siblings
for the backward queries, and `Op.Alpha.encloses_of_run` for the forward α-CROWN pass at `ℝ`. Each
holds on a successful real run of the graph.

The backward sweep takes no supplied ReLU slopes: its lower line has CROWN's adaptive slope, and the
supplied α slopes belong to the forward pass.
Relating a rounded result to a separate native execution also needs the finite-precision bridge
of [`TorchLean/Verify/RuntimeApprox`](../TorchLean/Verify/RuntimeApprox/README.md).

### Adding an operator

An operator is added to the passes in four steps:

1. Add the executable interval/affine transfer rule.
2. State the shape and payload assumptions it needs.
3. Add or extend its soundness theorem when the operator is to support graph-certificate
   claims.
4. Add a small verifier example or fixture if the rule is exposed through `lake exe verify`.

### Certificate acceptance

The library functions `IBPNode.check`, `CROWNNode.check` and `CROWNNode.replayDiagnostic` read
node certificates, and `lake exe verify` has no command for them. Of these, only
`CROWNNode.check` is a safety verdict with a theorem about the graph over `ℝ`.

`CROWNNode.check` decides a per-node α-CROWN certificate by `Certificate.FiniteArtifact.isAccepted`
(`CROWNNode.verdict_isAccepted_iff`). For nonempty vector linear/ReLU chains,
`FiniteArtifact.isAccepted` checks the supplied bounds against exact rational transfers, with no
binary32 replay. It rejects inward-rounded affine coefficients even when they agree with binary32
replay, and accepts bounds from any producer that dominate the exact transfers.
`FiniteArtifact.isAccepted_graph_sound` (in `TorchLean.Verify.Certificate.FiniteArtifact.Semantics`)
then proves that the original graph, read with the exact real values of those binary32 parameters,
satisfies every requested output inequality on the whole input box. The checker needs bounds for the
whole chain and at least one inequality, and it rejects every other graph. Native execution error is
a separate obligation. It decodes only the certificate's `ctx`, `crown` and `alpha`
(`Certificate.CROWNNode`); the `ibp` boxes and the phases are the trace `CROWNNode.Trace`, which
only `CROWNNode.replayDiagnostic` reads.

`CROWNNode.replayDiagnostic` is a diagnostic, not a safety verdict. It lists where a certificate
differs from Lean's binary32 replay with the operator graph's forward pass `Op.alphaStep?`. A CROWN
certificate may carry ReLU phases, which only fix ReLUs whose IBP interval already proves the phase.
`CROWNNode.mismatches` compares each entry with Lean's own replay table (`Op.tabulate` of
`CROWNNode.replayStep`) in one traversal (`NodeReplay.replayReports`). Each replayed entry reads
Lean's entries of the earlier nodes, never the certificate's, so a wrong entry is reported at its
node, and so is an entry computed from a wrong parent. `CROWNNode.replayAgrees_spec` turns one entry
per node and no report into equality of the certificate's affine table with Lean's. The result is a
theorem about the imported binary32 transcript, which need not enclose the graph, because the replay
rounds to nearest. After the layers `h = x + 1` and `y = h + 2 ^ -24` at `x = -1`, where
`y = 2 ^ -24`, the replayed upper form of `y` is `x + 1`, which is `0` there. On `y = relu x` over
`[-M, M]`, with `M` the largest finite value, `M - (-M)` overflows and the replayed upper form of
`y` is `0`, below `relu M = M`.

`IBPNode.check` accepts when every box contains Lean's binary32 IBP trace. Binary32 has no
`LawfulBoundOps` instance, so no theorem connects that acceptance to the graph over `ℝ`: it is a
(C) verdict. The [Safety Verdicts](VERIFY.md#safety-verdicts) section of `docs/VERIFY.md` lists
every verdict and the path it uses.

## `Op/` modules

- `Op.lean`, `Op/RunValues.lean`: node and constant access (`Op.constAt?`), the port layouts of a
  matrix product and a concatenation (`Op.matmulLayout`, `Op.catLayout`) and topological order
  (`Graph.TopologicallySorted`). At `ℝ`, `Op/RunValues.lean` holds the facts about a successful run
  that the enclosure proofs read (`Op.runValues` and the flat values of products and
  concatenations).
- `Op/Cert.lean`, `Op/Certify.lean`, `Op/CertSoundness.lean`: the IBP certificate on graphs of
  registered operators, with rules keyed on the operator and parameters as constant nodes.
  `Op.certify` computes it. Every box of a table that is the certificate step's fixpoint at every
  node (`Op.CertFixpoint`) encloses its node's flat value in a table of node outputs that is the
  fixpoint of the node evaluations (`Op.EvalFixpoint`). Those tables are the successful real runs
  (`Op.evalFixpoint_iff_run`). The enclosure theorem `Op.encloses_of_certFixpoint` assumes that the
  seed boxes enclose the graph inputs and has no premise on the operators, shapes or node order.
  `IBPNode.check` compares the boxes of a node certificate with those of `Op.runIBP` at binary32,
  not with `Op.cert?`.
  `Op/Conv.lean` relates a convolution's flat value and box to `Conv.forward` and `FlatBox.conv?`
  (`Op.conv?_of_channelsFirstConvBox?`).
- `Op/Exec.lean`: interval bound propagation on graphs of registered operators at any scalar with
  directed endpoint operations (`Op.runIBP`). Each operator has one entry in the rule table
  `Op.intervalRule` (`Op/Cert.lean`): the kind of its rule (`kind`) and the references its
  rule reads as constants (`consts`). The engine's rule `Op.ibp?` and the certificate rule
  `Op.cert?` pick their transfer by that kind: the shared rule `Op.shared?` at kind `shared`, a
  directed rule of the engine (`Op.directed?`) at kinds `backend` and `directed`, which for tanh,
  sigmoid, sine and cosine is the backend's enclosure, and no box at kind `unsupported`. The verify
  workflows `torchlean-ibp`, `torchlean-crown-ops` and `torchlean-transformer-ibp` run their IBP on
  it. `Op/ExecCert.lean` relates it to the certificate at `ℝ`. On a graph without those four
  operators (`NoBackendEnclosure`, no operator of kind `backend` in the table) the engine has
  every box of the certificate (`Op.runIBP_of_certify`). Those boxes enclose the node's value in
  every successful real run whose inputs the seeds enclose (`Op.runIBP_encloses_of_run`). On a graph
  whose operators all have kind `shared` or `unsupported` (`SharedOnly`) the engine's table is the
  certificate (`Op.runIBP_eq_certify`), and on a sorted such graph it satisfies `Op.CertFixpoint`
  (`Op.certFixpoint_runIBP`).
- `Op/DirectedBasic.lean`, `Op/DirectedNonlinear.lean`, `Op/Directed.lean`: `Op.runIBP` at a scalar
  with lawful endpoint operations. Every operator the engine boxes has a kind other than
  `unsupported` in `Op.intervalRule` (`Op.Directed.Supported`, `supported_of_ibp?`). These
  are copies, pointwise arithmetic, negation, squaring, absolute values, elementwise maxima and
  minima, ReLU, linear layers, plain and scaled matrix products, and the backend enclosures of exp,
  log, sqrt, reciprocal, tanh, sigmoid, SiLU, sine and cosine. They also include softplus,
  `safeLogSoftplus` with its scalar epsilon, sums and means over any axes with or without `keepdim`,
  sum, average, maximum and minimum pooling, and batch norm with running statistics. The list
  continues with layer norm, scaling, leaky ReLU, ELU and clamping by scalar constants, GELU, sinh,
  cosh, log-softmax, cumulative sums, select, padding, gather, embedding, sign, floor, ceiling,
  rounding, truncation and fractional part. It goes on with arctangent, arcsine, arccosine, erf,
  `exp x - 1`, `2 ^ x`, `arsinh`, tangent, `log (1 + x)`, `log2`, `log10`, the reciprocal square
  root, `fmax`, `fmin`, true and truncating division, atan2 and hypot. Contraction, fmod, remainder,
  copysign, `mulDiv` (`x y / z`) and its tangent `mulDivTangent`, softmax along an axis with or
  without a mask, uniform and Bernoulli mask samples and mean squared error are boxed too. So are
  the re-indexings permute, slice, flip, broadcast and `indexAt`, concatenation along an axis,
  convolution, and maxima and minima over any valid axes with either `keepdim`. Every box the engine
  returns encloses its node's flat value in a successful real run whose payload holds the reals of
  the rounded constants and whose graph inputs the seed boxes enclose
  (`Op.Directed.encloses_of_run`). `CROWN.Op.ibp?_encloses` proves the rule of one node sound on any
  real values its references read (`Op.Directed.RuleEncloses`), and `Op.Directed.step?_encloses`
  gives the step of one node of any sound rule on any table of boxes. The operators' enclosure
  lemmas are in `Op/DirectedBasic.lean` and, where they need the nonlinear endpoint operations, in
  `Op/DirectedNonlinear.lean`. A layer norm's box is the directed box of each row met with the
  uniform range of each entry, and it encloses the real layer norm
  (`Op.Directed.layerNormBox?_encloses`, `Op.Directed.layerNormRange_encloses`).
- `Op/Alpha.lean`: the forward pass (`Op.alphaStep?`) at `ℝ`. Every affine bound it gives a node
  encloses, at the input point, the node's flat value in a successful real run
  (`Op.Alpha.encloses_of_run`). The theorem assumes that the interval table encloses the run and
  that the designated input's value is the point. The slopes need no premise: a ReLU whose slopes
  are not a vector of its width in `[0, 1]` gets no forms (`ReLU.slopes?`).
  `CROWN.Op.alphaRule?_encloses` is the rule of one node, and `CROWN.Op.runAlphaCROWN_encloses`
  covers the engine's own table. `FlatBox/Affine/Real.lean` holds the real relaxation lemmas the
  α-CROWN and phased α-CROWN proofs share (the sign-split linear rule, the ReLU and phase
  relaxations) and the reading of affine bounds at an input point (`EnclosesAtInput`).
- `Op/ExecCROWN.lean`: CROWN on graphs of registered operators from an interval table. The backward
  pass (`Op.backwardObjective?`, `Op.affineBounds?`, `Op.nodeBounds?`, `Op.outputBoxCROWN?`,
  `Op.backwardObjectiveBox?`) runs a lower and an upper sweep of interval coefficients from an
  objective to the input. Products of two bounded operands (`mul`, `matmul`, `scaledMatmul`) take
  McCormick planes, a ReLU takes CROWN's chord above and its adaptive line below (`Op.reluTerm`),
  and a convolution with constant kernel and bias takes the transposed convolution. Each
  direction keeps the form of the shared rules alone when that is tighter on the input's box.
  `Op.affineBounds?` takes a matrix objective at a node. `Op.crownBoxes` is full CROWN on it (each
  node's box within its affine bounds on the input box), and `Op.runCROWN` reads every node's
  affine bounds over those boxes, per row the tighter of the query's and the box's constant
  forms. Every box a wrapper returns is met with its node's interval box (`Op.meetWith`, through
  the one intersection `FlatBox.combine .meet`), and an objective's box with the objective
  evaluated on that box; a disjoint meet is an error. There is no whole-graph check. On an
  imported graph each node refuses for itself, a box wrapper without the node's interval box is an
  error, and a sweep that cannot pass a node leaves the node's interval box. The output queries
  (`BoundRun.outputBox`, `Op.outputBoxCROWN?`, `Op.backwardObjectiveBox?`) take the graph output
  `i`, by default `0`, and a lowered graph (`IR.LoweredGraph`) is queried at its `graph` and
  `payload`. `Op.backwardObjectiveBox?` reads a table built from its input box (`Op.IntervalTable`:
  the boxes of `Op.runIBP`, or of `Op.crownBoxes` over such a table), whose boxes enclose every
  successful real run from that box (`Op.IntervalTable.Built.encloses`). A left-fold sum over any
  axes, with or without `keepdim`, sends its coefficient to every entry of its fiber
  (`Op.sumBackward?`, the broadcast back along `Shape.reduceAxes`), and a slice along any axes with
  any steps sends the coefficient of each output entry to the entry it reads, with zero elsewhere
  (`Op.sliceBackward?`, `Tensor.sliceBackward` on both endpoints). The forward pass
  (`Op.alphaStep?`, `Op.runAlphaCROWN`, `Op.outputBoxAlphaCROWN?`) gives α-CROWN affine bounds with
  ReLU slopes and phases, and bounds such a sum by its 0/1 fiber matrix (`Op.sumMatrix`). It
  reassociates the scalar's own arithmetic, so `Op.runAlphaCROWN` and `Op.outputBoxAlphaCROWN?` ask
  for an ordered field with the evidence `LawfulContext α`, which no rounded scalar has. The
  verification API's `alphaCROWN` algorithm runs `Op.outputBoxCROWN?`, and its report records the
  algorithm `crown`, printed `CROWN`.
- `Op/Backward.lean`, `Op/BackwardProduct.lean`: the backward pass of `Op/ExecCROWN.lean` at a
  scalar with lawful endpoint operations. The theorems hold at a supplied
  real point of the graph (`CROWN.Op.GraphPoint`) at which every operator node satisfies its real
  equations (`CROWN.Op.Equation`, `CROWN.Op.ProductEquation`), whether or not a query
  reaches the node. The interval table encloses a `GraphPoint`, and at it every constant node whose
  rounded value reads and flattens holds the reals of that flat value. The shared rules are sound
  (`CROWN.Op.affineRule_sound`, and at a convolution the transposed convolution rounded outward
  encloses the real adjoint, `CROWN.Op.convBackward?_sound`), so a sweep of them bounds the
  objective at the input's coordinates from below and above (`CROWN.Op.sweep_encloses`). The
  McCormick product rules and the ReLU lines are sound in their direction
  (`CROWN.Op.backwardRule_sound`, with `CROWN.Op.reluTerm_sound` and `CROWN.ReLU.chordUpper_sound`),
  so a sweep of direction `dir` bounds the objective in that direction (`CROWN.Op.sweep_bound`). The
  queries `Op.backwardObjective?`, `Op.affineBounds?`, `Op.nodeBounds?`, `Op.backwardObjectiveBox?`
  and `Op.outputBoxCROWN?` enclose what they bound (`CROWN.BoundRun.outputBox_encloses` and its
  siblings). `FlatBox/Backward/Real.lean` holds the lemmas they use about the coefficient state
  and affine forms: the real reading of the state, the transposed linear and concatenation rules,
  and the reverse fold over the positions. The sum rule is proved from `Tensor.dot_reduce_sum`
  (`TorchLean/Tensor/Reduce/Fibers.lean`): a sum over any axes is the adjoint of the broadcast back
  along `Shape.reduceAxes` for the finite dot product. The slice rule is proved from
  `Tensor.inner_slice` (`TorchLean/NN/Op/Select.lean`): `Tensor.sliceBackward` is the adjoint of
  the slice.
- `Op/BackwardRun.lean`: the point and the equations from a successful real run of the graph on a
  payload holding the reals of the rounded constants (`CROWN.Op.graphPoint_of_run`,
  `CROWN.Op.equation_of_run`, `CROWN.Op.productEquation_of_run`). With them the queries
  enclose the run's flat values with no premise on the point
  (`CROWN.BoundRun.outputBox_encloses_of_run` and its siblings, and `CROWN.Op.runIBP_encloses`). So
  do the boxes and affine bounds of full CROWN (`CROWN.Op.crownBoxes_encloses`,
  `CROWN.Op.runCROWN_encloses`).

## Optional input subdivision

`Graph.Refinement.bound enclose input budget` (`FlatBox/Transfer.lean`) refines the result of an
enclosure procedure by splitting its input box. With interval bound propagation it uses the
transfers of every supported layer, with no Transformer-specific path. Other graph
inputs and parameters keep their original boxes and values.

For example, over `x ∈ [-1, 1]`, the range of `ReLU(x) + ReLU(-x)` is `[0, 1]`. Independent
interval evaluation gives `[0, 2]`, and splitting at zero and taking the hull of both results gives
`[0, 1]`, each widened by the outward rounding of a rounded scalar: in `Float` the second box is
`[-2^-1074, 1 + 2^-51]`. Likewise, splitting can improve the lower bound on `x * x`.
A dense layer with independent input coordinates may already have tight bounds and see no gain.
Input-independent activation fallbacks such as `[0, 1]` also need not improve.

The budget counts binary splits over the whole split tree, so there are at most
`2 * budget + 1` IBP calls. Zero budget returns the ordinary enclosure. No representable interior
midpoint means no split. Both child results are required, and a failed branch keeps the parent
result. Child results are combined by a hull and then intersected with the parent bound, so a
successful refinement never widens it. Invalid boxes or incompatible output dimensions are
rejected before they can become graph output certificates.

The artifact checker accepts the same option:
`Certificate.IBP.check G P inputs output path (refinement := some (k, budget))`,
splitting the box of graph input `k`. Its default performs a single pass, so a split budget is a
runtime and precision tradeoff the caller opts into.

In `FlatBox/Refinement.lean`, `Graph.Refinement.splitAt_covers` proves that every real input in a
parent box belongs to at least one child. The enclosure procedure also needs sound transfer rules:
subdivision proves nothing about rounded LayerNorm or other backend operations.

## Infoview panels

The panels of `Widget.lean` show CROWN and IBP bound propagation over a graph of registered
operators (`IR.Graph`): which nodes got bounds, the shapes and flattened dimensions the
propagation works on, and small previews of the vectors and matrices involved. The panels are for
debugging and teaching: rendering a bound does not check it. They build on the tensor panel of
[`TorchLean/NN/Widget`](../TorchLean/NN/Widget/README.md).

`#crown_view g, boxes, affine` shows a per-node table of the interval boxes of `CROWN.Op.runIBP`
and the affine bounds of `CROWN.Op.runCROWN` (`#crown_view g, boxes` without affine bounds), and
`#bounds_tightness_view g, boxes` shows the interval width `hi - lo` per node.

Import `TorchLean.Verify.CROWN.Widget`. The [widget
gallery](../TorchLeanExamples/DeepDives/WidgetGallery.lean) runs both commands on a small
graph.

## References

- Gowal, Dvijotham, Stanforth, Bunel, Qin, Uesato, Arandjelović, Mann and Kohli (2018), "On the
  Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models",
  arXiv:1810.12715.
- Zhang, Weng, Chen, Hsieh and Daniel (2018), "Efficient Neural Network Robustness Certification
  with General Activation Functions", NeurIPS 2018, arXiv:1811.00866.
- Xu, Shi, Zhang, Wang, Chang, Huang, Kailkhura, Lin and Hsieh (2020), "Automatic Perturbation
  Analysis for Scalable Certified Robustness and Beyond", NeurIPS 2020, arXiv:2002.12920.
- Xu, Zhang, Wang, Wang, Jana, Lin and Hsieh (2021), "Fast and Complete: Enabling Complete Neural
  Network Verification with Rapid and Massively Parallel Incomplete Verifiers", ICLR 2021,
  arXiv:2011.13824.
- Shi, Zhang, Chang, Huang and Hsieh (2020), "Robustness Verification for Transformers", ICLR 2020,
  arXiv:2002.06622.
- McCormick (1976), "Computability of global solutions to factorable nonconvex programs: Part I.
  Convex underestimating problems", Mathematical Programming 10(1), 147-175, doi:10.1007/BF01580665.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/

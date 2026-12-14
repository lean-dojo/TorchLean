# The verification layer

Here we collect the checkers in `TorchLean/Verify` and the soundness theorems that explain what
each check establishes. See the [worked example](../TorchLean/Verify/README.md).

File names that do not start with `TorchLean/` or `TorchLeanExamples/` are relative to
`TorchLean/Verify`.

## Directories and files

- [`CROWN/`](../TorchLean/Verify/CROWN/README.md) and `CROWN.lean`: CROWN/LiRPA-style bound
  propagation over graphs of registered operators (`IR.Graph`), its certificate data and its proofs.
  `CROWN.lean` holds the interval boxes (`Box`) and the evaluation of affine forms on them
  (`TorchLean.Linear.evalOnBox`). The passes run on a lowered graph (`IR.LoweredGraph`) at its
  `graph` and `payload`, and `CROWN/Arithmetic.lean` holds `withArithmetic`, which runs a bound
  computation under native `Float32` or the bit-level `ExecFloat.Binary 8 23`. The infoview panels
  for IBP boxes and CROWN affine bounds (`#crown_view`) are in `CROWN/Widget.lean`.
- `Camera.lean`: camera box certificates (`TorchLean.Camera`), 3D points with a 3×4 camera matrix
  and a claimed 2D box, the property `BoxCameraCert.Valid` that every point has positive depth and
  projects into the image and, up to a tolerance, into the box, its checker `checkCert` with
  `checkCert_sound`, and interval theorems for projections whose inputs lie in intervals. The
  [Geometry3D example](../TorchLeanExamples/Verification/Geometry3D/README.md) reads these
  certificates from JSON.
- `Capture.lean` and `Capture/`: the checks of the `ir` command, which check a captured typed IR
  artifact and can run supplied arguments or compare reference outputs. `checkErrorBound`
  (`Capture/Error.lean`) re-executes two captured programs on the reference runtime of the
  operator IR and checks a rational absolute error budget at their supplied arguments.
- `Certificate/`: JSON certificate formats and executable recomputation checkers, including IBP and
  α-CROWN local node artifacts. `CROWNNode.check` decides a CROWN node certificate with
  `FiniteArtifact.isAccepted` (`Certificate/FiniteArtifact.lean`), which checks its binary32 affine
  bounds for linear/ReLU chains against exact rational transfers, and
  `FiniteArtifact.isAccepted_graph_sound` proves the requested output inequalities for the original
  graph under the exact real values of its binary32 parameters. `CROWNNode.replayDiagnostic` lists
  where the certificate differs from Lean's binary32 α-CROWN replay, with ReLU phases that IBP
  already implies and no beta multipliers or branch splits. It is a diagnostic, not a safety
  verdict. Both are library APIs with no `scripts/lake.sh exe verify` command.
- `Coverage/`: the `#roundoff_coverage` runs over the operator specifications, by family
  (elementwise, indexing, layers, losses, ordering, pointwise, tensor composites and tensor
  operations), for the structure specifications and tape operations, and for the scalar and
  tensor functions of `TorchLean/NN/RL/` and `TorchLean/NN/Optimizer/` (`Coverage/Training.lean`).
  Each run declares a theorem for every route it proves.
- [`Floats/`](../TorchLean/Verify/Floats/README.md): the rounded reals `Rounded format` of a binary
  format and finite configured arithmetic read as rounded reals and for reduction proofs
  (`Floats/IEEE754.lean`).
- [`LibTorch/`](../TorchLean/Verify/LibTorch/README.md): the agreement contract for native LibTorch
  arithmetic in the formats of FloatLib's configured binary family, and the deterministic CUDA sum
  `reduceSumTree`.
- `Lyapunov.lean`: Lyapunov certificates, a box with bounds on a candidate `V` and its orbital
  derivative `V̇`, the proposition `Cert.ValidFor` that they enclose the candidate on the box, and
  the sign conditions `V > 0` and `V̇ < 0` it gives (`Cert.sign_conditions`).
- `Monotonicity.lean` and `Monotonicity/`: exact nonnegative-weight certificates for linear/ReLU
  chains, with a theorem from JSON text acceptance to global componentwise monotonicity over real
  inputs.
- `Numeric/`: absolute-tolerance comparisons for artifact replay (`Numeric/ApproxEq.lean`) and
  exact endpoint interval addition (`Numeric/Interval.lean`).
- `NumericalCertificate.lean` and `NumericalCertificate/`: numerical certificates of a graph,
  linked to the backend kernel plan. `NumericalCertificate.check` rebuilds a certificate's range
  rows and kernel-plan audit from the graph and accepts it only when both match.
- `ODE.lean`: the real corridor theory of scalar ODEs (`TorchLean.ODE`): a solution of the clamped
  ODE stays between a sub- and a super-solution and solves the original ODE, on `[0, T]` and with
  the walls held constant after `T`, and a continuous decoded binary trajectory is constant.
- `Reveal/`: the tree that a kernel adds its entries along, rebuilt from its results on probe
  inputs after FPRev (Xie, Gao, Wang and Xue), for a kernel whose source does not say which tree it
  uses (`TorchLean.Reveal`). For a fold in Lean the reconstruction is proved (`reveal_fold`, and
  `Binary.reveal_fold` for the binary formats in FloatLib's model). For a kernel outside Lean the
  outcome is a `Record` of the tree with the implementation, library, device, dtype and settings it
  ran with, which is evidence, not proof. `Record.abs_fold_sub_le` bounds a fold of rounded
  addition in an order with the record's tree at the record's depth. `torchlean reveal_order` and
  `#reveal_order` reveal a kernel at several counts, and
  [ROUNDOFF.md](ROUNDOFF.md#tensors-in-roundoff) has the details.
- [`Robustness/`](../TorchLean/Verify/Robustness/README.md): Lipschitz bounds for linear layers and
  two-layer ReLU MLPs, and margin lemmas that keep an `argmax` classifier stable under small ℓ∞
  perturbations. A CROWN margin proof for a small MLP is in the
  [Robustness examples](../TorchLeanExamples/Verification/README.md).
- `RuntimeApprox.lean` and [`RuntimeApprox/`](../TorchLean/Verify/RuntimeApprox/README.md): the
  approximation predicates `ApproxScalar` and `ApproxTensor`, and rounding-error theorems for
  runtime operators, reductions, graphs and optimizers.
- `Stable/`: when a program's result is informative, a mixed relative and absolute error bound
  whose radius stays below the result's magnitude (`Stable/Criterion.lean`), certificates that a
  program meets such a bound in every format of a set (`Stable/Certificate.lean`), and programs
  that round a real target once in a configured binary format (`Stable/Once.lean`).
- `UniversalApproximation/` and [`Approximation/`](../TorchLean/Verify/Approximation/README.md):
  ReLU approximation bounds under rounded and configured binary arithmetic, and the interval
  semantics of ReLU networks in configured binary formats (`Approximation/FloatInterval/`).
- `VNNLib.lean`: VNN-LIB unsafe regions (`TorchLean.VNNLib`), disjunctions of conjunctions of
  linear rows over a network's outputs, and `Property.refutedBy`, which refutes one with any row
  bounds, such as the box bounds `RowBound.ofBox`. For every scalar with lawful bound operations,
  `Property.refutedBy_ofBox` proves that a property it refutes has no unsafe output in the box. The
  [VNN-COMP example](../TorchLeanExamples/Verification/VNNComp/README.md) also supplies CROWN
  objective row bounds.
- `Report.lean`: the request vocabulary of `trained.verify` (`Algorithm`, `Property`) and the
  `Report` it returns.
- `Trainer.lean`: `trained.verify` (`Trainer.TrainedModel.verify`), which lowers its named arguments
  to a verifier input region and returns a validated report.
- `DecimalRounding.lean`, `JSON.lean` and `Tensor.lean`: the helpers the checkers share. They round
  an exact JSON decimal once, in a chosen direction, into a binary format, read the rationals,
  boxes and `format` fields of certificates, and load tensors from JSON payloads of checked shape.

## Workflows

Verification in TorchLean follows one of five workflows.

1. A Lean-native model is lowered to a graph of registered operators (`IR.Graph`), interval
   or affine bounds are propagated over the graph, and the checker reports whether the requested
   output relation follows from those bounds.

2. An external tool produces an artifact, such as an alpha-beta-CROWN-style certificate or exported
   JSON bounds. Lean parses the artifact and checks the predicate the format claims.

3. A scientific ML script exports small PDE or dataset artifacts. Lean reloads the residual
   expression, boxes, weights, samples, or intervals and checks the stated containment or residual
   condition.

4. A theorem-backed fragment connects the executable checker to a mathematical statement. A checked
   artifact then becomes part of a formal claim, with the Lean hypotheses and the producer
   assumptions visible at the call site.

5. A domain-specific checker tests a smaller artifact predicate: projected-corner containment,
   ODE corridor inequalities, PINN residual bounds, or a classifier margin derived from computed
   bounds. A guarantee about a trajectory or every input also needs the corresponding semantic
   soundness theorem.

In each of them Lean reads a small artifact or a lowered graph, checks its shape and schema fields,
recomputes the claim and names the assumptions left outside Lean.

## Verifying a trained model

A trained model is checked over the L∞ ball of radius `r` around `center` with
`trained.verify center (radius := r)`, which returns a `Verification.Report` holding the bounds and
the choices that produced them. The bounds concern the recorded verifier graph, so applying a
report to the original finite-precision execution needs a source correspondence argument for the
complete model. A result that carries no lowered model, such as the result of a `.cpu α` session,
makes `trained.verify` throw a user error.

The defaults are the `crown` algorithm, directed CROWN (`CROWN.Op.outputBoxCROWN?`), and the
`outputBounds` property. `(algorithm := .ibp)` selects interval bound propagation.
`(algorithm := .alphaCROWN)` runs directed CROWN too, and its report records the algorithm `crown`,
printed `CROWN`: the α-CROWN forward pass `CROWN.Op.outputBoxAlphaCROWN?` needs the exact algebra
`LawfulContext α`, which `trained.verify` does not ask for. Call it directly at an exact scalar.
`(property := .topLabel label)` checks that output `label` stays strictly above every other output:

```lean
-- Inside a `do` block, with a `trainer`, a `dataset` and an input `center`:
let trained ← trainer.train dataset { steps := 120 }
let report ← trained.verify center
  (radius := 0.10)
  (property := .topLabel 0)
report.printSummary
```

`TorchLeanExamples/Verification/MLPTrainVerifyWorkflow.lean` runs this workflow with
`scripts/lake.sh exe verify -- torchlean-mlp-workflow`.

## What is proved and what is checked

### Producers and tolerances

Any decimal tolerance a checker allows is part of its format. Soundness of the external producer
is a separate claim, which needs an exporter or provenance argument, a replayable certificate, or
a theorem about the producer.

### Soundness theorems of the bound passes

The soundness theorems of the graph passes are in `CROWN/Op/`, and the convolution, LayerNorm and
relaxation lemmas they use are in `CROWN/Conv/`, `CROWN/LayerNorm/`, `CROWN/Activation/` and
`CROWN/FlatBox/`. Among them, `Op.Directed.encloses_of_run`,
`CROWN.BoundRun.outputBox_encloses_of_run` and `Op.Alpha.encloses_of_run` are in
`TorchLean.Verify.CROWN.Op.Directed`, `TorchLean.Verify.CROWN.Op.BackwardRun` and
`TorchLean.Verify.CROWN.Op.Alpha`, and the IBP certificate soundness `Op.encloses_of_certFixpoint`
is in `TorchLean.Verify.CROWN.Op.CertSoundness`.

### Lowering a model to the IR

`IR.lowerForward` runs a TorchLean program under the recording interpreter `RecordM`, builds the
graph of registered operators of the recorded typed graph (`IR.OpGraph`) and checks its
structure. A sequential model lowers as `IR.lowerForward (nn.Sequential.forward model) state`.
On every input it returns the recorded graph's value (`IR.lowerForward_eq_ok`,
`IR.OpGraph.eval_toLoweredGraph`), and no theorem relates the recorded graph to the source program.
It lowers stable log-softmax to the IR's `logSoftmax` node, which evaluates `Tensor.logSoftmax`
itself. The logarithm of computed softmax probabilities would round differently, even without
underflow. An operator whose table rule reads no optional capability of the scalar is recorded as
one node, among them tanh-approximate GELU and true division. Exact GELU, which reads `erf`, and
truncating and floor division, which read the rounding capability (`Op.need`), are refused. Slicing
uses the general slice, and selecting one coordinate along an axis (`indexAt`) adds a reshape that
drops the length-one dimension. Clamp puts each bound before the value in its maximum and minimum,
while `Context.clamp` puts the value first, so when the value and a bound are both NaN the graph
carries the bound's NaN. Clamp in a scalar context with differentiation metadata
(`Algebraic.detach?` is `some`) is refused, because the graph cannot clear its tangents
conditionally at the bounds.

### Transfer coverage

The CROWN engine's executable transfer coverage is a separate boundary from the lowering. Its matrix
products promote vector operands and broadcast compatible leading batch axes. Convolution validates
its groups, dilation and both padding sides, and LayerNorm uses the full trailing normalized shape.
The [CROWN geometry contracts](CROWN.md#tensor-geometry) give each operator's limits and the
soundness theorems that cover them.

## Safety verdicts

A public API that returns a safety verdict decides it in one of three ways: (A) a checker with a
soundness theorem about the real (`ℝ`) semantics, (B) agreement with the rounded binary32 affine
replay, which can fail to enclose the real graph, or (C) host `Float` or binary32 evaluation with no
theorem about the real graph. No verdict uses (B). `CROWNNode.replayDiagnostic` and
`CROWNNode.replayAgrees` compare a CROWN node certificate with the replay, and they are
diagnostics.

| Verdict (`verify` command) | Path | Theorem or reason |
| --- | --- | --- |
| `Certificate.CROWNQuery.check`, `CROWNQuery.isJsonAccepted`, `CROWNQuery.checkText` and `isTextAccepted` (`crown-query`) | A | `CROWNQuery.check_sound`, `isJsonAccepted_sound`, `isTextAccepted_sound` |
| `CROWNNode.check`, `CROWNNode.verdict`, `FiniteArtifact.isAccepted` | A | `CROWNNode.verdict_isAccepted_iff`, `FiniteArtifact.isAccepted_sound`, `FiniteArtifact.isAccepted_graph_sound` |
| `Monotonicity.Certificate.check`, `Certificate.isAcceptedJson`, `Monotonicity.checkText` and `Certificate.isAcceptedText` | A | `Certificate.check_sound`, `Certificate.isAcceptedJson_sound`, `Certificate.isAcceptedText_sound` |
| `Json.isAccepted`, `Json.checkText` | A, given a sound check | `Json.isAccepted_sound`, `Json.checkText_sound` |
| `Distillation.isWithinTolerance` | A | `isWithinTolerance_sound` |
| `Capture.checkErrorBound`, `Capture.checkPredictionStable` | A, about the binary reference runtime, not `ℝ` | `checkErrorBound_sound`, `checkPredictionStable_sound` |
| `IBPNode.check` | C | binary32 has no `LawfulBoundOps` instance, so `Op.Directed.encloses_of_run` does not apply |
| `IBP.check` (`ibp-cert`) | C | host `Float` |
| `AbCROWNLeaf.check` (`abcrown-leaf`) | C | exact rational consistency of the leaves only, as the format has no graph |
| `Capture.check` (`ir`, Python `torchlean.verify`) | C | types and runs on the reference runtime |
| `Trainer.TrainedModel.verify`, `Verification.forLowered`, `Verification.Result.fromBounds` (`torchlean-mlp-workflow`) | C | host `Float` bounds, read outward from the runtime scalar (`EndpointRead`) |
| `NumericalCertificate.check` | C | IEEE execution in the certificate's format with no real enclosure |
| `camera-box3d-cert`, `pinn-cert`, `pinn-cli`, `pinn-dataset-check`, `spline-cert`, `ode`, `vnncomp-mnistfc` | C | host `Float`, binary32 or unproved exact rational checks |

## Public imports

- `TorchLean.Verify.Trainer`: `trained.verify`, imported next to the trainer modules.
- `TorchLean.Verify.Certificate.IBP`, `TorchLean.Verify.Certificate.IBPNode` and
  `TorchLean.Verify.Certificate.CROWNNode`: output-box IBP certificates, per-node IBP certificates,
  and the verdict and replay diagnostic of per-node α-CROWN certificates.
- `TorchLean.Verify.Certificate.FiniteArtifact.Semantics`: the finite binary32 affine artifact
  checker and its soundness theorem `FiniteArtifact.isAccepted_graph_sound`.
- `TorchLean.Verify.Certificate.AbCROWNLeaf`: consistency checks of converted alpha-beta-CROWN leaf
  artifacts.
- `TorchLean.Verify.Certificate.CROWNQuery.JSON`: exact dense/ReLU CROWN output-query checker and
  acceptance-to-safety theorems.
- `TorchLean.Verify.Monotonicity.JSON`: exact monotonicity decoder, checker, and soundness theorems.

## Commands

### Exact CROWN output queries

Run `scripts/lake.sh exe verify -- crown-query <query.json>`, or import
`TorchLean.Verify.Certificate.CROWNQuery.JSON` and call
`TorchLean.Certificate.CROWNQuery.checkText`, on a document such as:

```json
{
  "format": "crown_query_v1",
  "input_dim": 1,
  "input": {"lo": ["-1"], "hi": ["1"]},
  "layers": [
    {"kind": "linear", "weights": [["1"], ["-1"]], "bias": ["0", "0"]},
    {"kind": "relu", "alpha": ["1/2", "1/2"]},
    {"kind": "linear", "weights": [["1", "1"]], "bias": ["0"]}
  ],
  "query": {"weights": [["1"]], "bias": ["-3/2"], "strict": true}
}
```

The query asks whether `relu(x) + relu(-x) < 3/2` for every real `x` in `[-1, 1]`.
Each query row means `weights * output + bias < 0`, or `≤ 0` when `strict` is false, and all rows
must hold. The checker keeps the affine dependence on the original input, recomputes linear
sign-split and α-ReLU transfers with the CROWN operations, and bounds the final query over the
input box. It checks that each proposed α lies in `[0, 1]`.

The optional field `"slope_bits"` sets how the chord above an unstable ReLU is computed. For a
natural number `b`, 64 when the field is absent, the slope `u / (u - l)` is rounded down to a
multiple of `2⁻ᵇ` and the bias is the larger of the gaps that keep the line on or above ReLU at `l`
and at `u`. `null` keeps every slope exact. A slope that is already such a multiple is kept, so
small dyadic examples get the exact chord. With exact slopes the bit length of the bounds grows
geometrically with the number of ReLU layers, and with rounded ones it grows by about `b` plus the
bits of the weights per layer: a chain of five hidden ReLU layers of width 16 is checked in 0.24 s,
and in 31 s with exact slopes. A rounded chord lies on or above the exact one, so a query whose
bound is the exact CROWN bound to the last bit needs `null`.

Parameters and endpoints are exact integer/fraction strings. Unsupported operations, malformed
dimensions, invalid fractions, reversed boxes, empty input/output/query dimensions, repeated
object keys and invalid α values reject. No external affine bounds are trusted. Failure means the
checker didn't prove the query, which need not mean the property is false. The text is read once
(`Json.readText`: `Certificate.DecimalJson.parse`, then the Lean `Json` built from it as
`Lean.Json.parse` builds one), and `checkText` returns the decoded query or why it is refused;
`isTextAccepted` is whether it returned a query. The theorems on text state that `Json.readText`
read the document, not `Lean.Json.parse`: that the two agree is a property of the construction,
neither proved nor tested, since the loops of `Lean.Json.parse` are `partial` definitions with no
equations.

`CROWNQuery.check_sound`, `isJsonAccepted_sound`, and `isTextAccepted_sound` prove that acceptance
implies every decoded output inequality for every real input in the decoded box. The inequalities
are a `CROWNQuery.Inequalities`, whose `check` and `check_sound` are also the last stage of
`FiniteArtifact.Decoded.check`, on the supplied bounds instead of recomputed ones. The model is an
`nn.Sequential` of `nn.Layer.linear` and `nn.Layer.op .relu` layers, evaluated over the reals by
the total pure interpreter `nn.Sequential.forwardState (m := Id)`. These theorems require no
producer-soundness, local-transfer, or graph-coverage hypothesis.

The format is separate from the binary32 node-replay JSON format, and it covers no ONNX
translation, floating-point deployment, β dual variables, cuts or branch-tree coverage. A model
producer has to establish that the decoded network is the model it intends to verify.

### Exact monotonicity certificates

Import `TorchLean.Verify.Monotonicity.JSON` and use
`TorchLean.Monotonicity.Certificate.isAcceptedText` on a document such as:

```json
{
  "format": "monotonicity_v1",
  "input_dim": 2,
  "layers": [
    {"kind": "linear", "weights": [["1/3", "0"]], "bias": ["-7"]},
    {"kind": "relu"}
  ]
}
```

Each weight and bias is an exact integer or fraction string. The decoder checks all layer
dimensions and rejects malformed rational strings, numeric JSON parameters, repeated object keys
and unsupported operations. The weight check accepts nonnegative entries and allows arbitrary
biases. It's sufficient but incomplete: some monotone networks contain negative weights and are
rejected.

`check_sound` is one theorem over any linearly ordered field with a lawful `Context`, such as `ℝ`,
or `ℚ` with `TorchLean.RationalAlgebraic` open: the model of an accepted certificate preserves
componentwise order (`PreservesOrder`). `Certificate.isAcceptedJson_sound` and
`Certificate.isAcceptedText_sound` apply it at `ℝ`, so every accepted document decodes to an
`nn.Sequential` model whose real evaluation preserves componentwise order for every ordered pair of
real inputs. None of the three needs a producer-soundness or local-transfer hypothesis. They concern
the model recorded in the document, and its correspondence to an ONNX file, deployment arithmetic or
CROWN/branch-and-bound certificates is outside this format.

### Other verification workflows

Run the curated verification suite:

```bash
scripts/lake.sh exe verify -- all
```

The commands of the TorchLean-native graph workflows are in the
[verification examples](../TorchLeanExamples/Verification/README.md#graph-workflows).

Run a compact consistency check of a converted alpha-beta-CROWN leaf artifact:

```bash
scripts/lake.sh exe verify -- abcrown-leaf
```

The checker confirms that the leaf boxes lie inside the root and together cover it, and that each
leaf has a coordinate whose reported lower bound exceeds its threshold. Those lower bounds are the
producer's numbers and TorchLean doesn't recompute them, so a pass means the artifact is
consistent and says nothing about the network.

The IBP certificate fixture and what its check establishes are in the
[verification examples](../TorchLeanExamples/Verification/README.md#ibp-certificate).

The application checkers `pinn-cert`, `pinn-cli`, `pinn-dataset-check`, `ode`, `spline-cert`,
`camera-box3d-cert` and `vnncomp-mnistfc` are documented in the example READMEs listed under
[Example Groups](../TorchLeanExamples/Verification/README.md#example-groups).

The command registry is `TorchLeanExamples.Verification.CLI`. `scripts/lake.sh exe verify --help`
prints the available commands.

## Documenting a checker

A checker names five things in its code or README:

1. the object being checked,
2. the file format or runtime object that may provide candidate data,
3. the predicate recomputed inside Lean,
4. the theorem, if any, that lifts the check to a mathematical statement,
5. the producer, solver, runtime or floating-point assumptions left outside Lean.

A successful run then identifies the object, the predicate, the theorem layer when one applies,
and the producer or runtime assumptions it leaves open.

## References

- Gowal, Dvijotham, Stanforth, Bunel, Qin, Uesato, Arandjelović, Mann and Kohli (2018), "On the
  Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models",
  arXiv:1810.12715.
- Zhang, Weng, Chen, Hsieh and Daniel (2018), "Efficient Neural Network Robustness Certification
  with General Activation Functions", NeurIPS 2018, arXiv:1811.00866.
- Singh, Gehr, Püschel and Vechev (2019), "An Abstract Domain for Certifying Neural Networks", Proc.
  ACM Program. Lang. 3 (POPL), pp. 1-30, doi:10.1145/3290354.
- Xu, Shi, Zhang, Wang, Chang, Huang, Kailkhura, Lin and Hsieh (2020), "Automatic Perturbation
  Analysis for Scalable Certified Robustness and Beyond", NeurIPS 2020, arXiv:2002.12920.
- Xu, Zhang, Wang, Wang, Jana, Lin and Hsieh (2021), "Fast and Complete: Enabling Complete Neural
  Network Verification with Rapid and Massively Parallel Incomplete Verifiers", ICLR 2021,
  arXiv:2011.13824.
- Wang, Zhang, Xu, Lin, Jana, Hsieh and Kolter (2021), "Beta-CROWN: Efficient Bound Propagation with
  Per-neuron Split Constraints for Complete and Incomplete Neural Network Robustness Verification",
  NeurIPS 2021, arXiv:2103.06624.
- Xie, Gao, Wang and Xue (2024), "Revealing Floating-Point Accumulation Orders in Software/Hardware
  Implementations", arXiv:2411.00442.

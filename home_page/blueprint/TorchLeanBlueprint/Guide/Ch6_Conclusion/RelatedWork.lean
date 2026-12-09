import VersoManual
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

/-! Guide page: TorchLean's relation to existing work. -/

#doc (Manual) "Related Work" =>
%%%
tag := "related-work"
file := "Related-Work"
%%%

TorchLean touches several research areas: compilers for ML programs, verified compilation, the
semantics of tensor languages, automatic differentiation, floating-point error analysis, neural
network verification and the testing of ML libraries. For each area we describe the work closest
to ours and say which part of TorchLean overlaps with it: what is proved, what is checked on
supplied inputs and what is left to external tools. Each comparison names the Lean declarations it
rests on, so it can be checked against the library.

# ML Compiler Infrastructure

[XLA](https://openxla.org/xla) and TVM {Informal.citep tvm2018}[] compile ML programs into
efficient code for CPUs, GPUs and accelerators. PyTorch 2 {Informal.citep pytorch2024}[] captures
Python programs as FX graphs {Informal.citep fx2022}[] with TorchDynamo and compiles them with
TorchInductor, which generates Triton {Informal.citep triton2019}[] kernels for GPUs. JAX
{Informal.citep jax2018}[] traces Python functions and compiles the traces with XLA. MLIR
{Informal.citep mlir2021}[] provides the dialect infrastructure that StableHLO is built on, and the
[StableHLO specification](https://openxla.org/stablehlo/spec) describes StableHLO as a portability
layer between ML frameworks and ML compilers. The intermediate representations of these systems
exist to be optimized and lowered to fast code.

TorchLean doesn't optimize framework programs. It imports supported fragments of them into one
typed IR whose steps are operators of `TorchLean.Op`, each with a Lean semantics: FX graphs and
core ATen operators from PyTorch, jaxprs from JAX, StableHLO modules as MLIR text, bytecode or
portable artifacts, and the static fragment of ONNX models. Control flow other than JAX's `cond`,
`scan` and `while` and torch.export's `torch.cond`, `while_loop`, `map` and `invoke_subgraph` is
rejected, and so is every operation without a lowering rule ({src "docs/IR.md"}[`docs/IR.md`]).
The StableHLO importer reads each operation as the `jax.lax` call whose semantics coincide with
the specification's, and it follows the specification where the two differ
({ref "stablehlo"}[StableHLO]). The importers are Python code with no proof that they translate
faithfully. What Lean checks is the loaded artifact: `TorchLean.IR.load_ok` states that a loaded
program passes `Program.check` and its payload passes `Payload.check`. An artifact also fixes one
arithmetic schedule, where XLA may compile the same program with another, for example by replacing
division by a broadcast divisor with multiplication by a rounded reciprocal. Agreement with a
compiler's results is therefore something TorchLean tests on supplied inputs, as described under
differential testing below.

# Verified Compilers and Translation Validation

CompCert {Informal.citep compcert2009}[] and CakeML {Informal.citep cakeml2014}[] are compilers
with machine-checked proofs that compilation preserves the semantics of every source program, and
Vellvm {Informal.citep vellvm2012}[] formalizes the LLVM IR in Coq to verify program
transformations. {Informal.citet boldo2015}[] extend CompCert's guarantees to floating-point
computations. Translation validation {Informal.citep pnueli1998}[] checks each run of a compiler
instead of the compiler itself, and Alive {Informal.citep alive2015}[] proves LLVM peephole
optimizations correct with an SMT solver.

TorchLean has proofs of this kind for two specific translations, not for an ML compiler as a whole.
`IR.lowerForward_eq_ok` proves that a successful lowering of a TorchLean program returns, on every
input, the value of the typed graph that the recording interpreter records, and no theorem relates
that recorded graph to the source program ({src "docs/VERIFY.md"}[`docs/VERIFY.md`]). For GPU
kernels, `denotes_emit` proves that the CUDA source the emitter generates denotes the Lean
expression it came from, for any scalar arithmetic and for input reads that are bounds-checked
loads. The grammar and semantics of that source cover only what the emitter produces.
`Thread.denotes_source` and `Block.denotes_source` prove the same for thread and block programs.
The compilers that turn this source into machine code, NVRTC on NVIDIA GPUs and hipRTC on AMD GPUs,
GPU execution and the barrier semantics of `__syncthreads()` are outside the proofs
({ref "gpu-and-cuda"}[GPU Execution]). In the terms of this section, TorchLean has a verified code
generator into a source language whose compiler is trusted.

# Semantics of Tensor Languages

ATL {Informal.citep atl2022}[] is a functional tensor language in Coq whose scheduling rewrites are
verified to preserve its semantics, and it derives the optimizations of Halide
{Informal.citep halide2013}[] as sequences of such rewrites. TACO {Informal.citep taco2017}[]
compiles sparse tensor algebra. Dex {Informal.citep dex2021}[] and Remora
{Informal.citep remora2014}[] put index sets and array ranks into the type system, and Futhark
{Informal.citep futhark2017}[] compiles nested data parallelism in a purely functional language to
GPU code.

A TorchLean tensor carries its shape in its type. `Tensor α s` holds a buffer and the proof
`size_eq : storage.size buffer = Shape.size shape`
({src "TorchLean/Tensor/Rep.lean"}[`TorchLean/Tensor/Rep.lean`]). In the IR every operator has one
shape rule, and `Op.rule?` gives its executable rule at a scalar type, or `none` where the scalar
lacks a capability the operator reads; a custom operation runs the checked program of its node.
`Program.run_eq_foldlM` states that the run of a checked program with a checked
payload is its fold over the steps, so a proof about an imported program can proceed one step at a
time ({ref "operator-semantics"}[Operator Semantics]). The operator semantics follow the
PyTorch and `jax.lax` documentation that their docstrings cite, and the StableHLO importer follows
the StableHLO specification. Agreement with a framework's execution is checked on supplied inputs,
not proved. TorchLean has no verified rewrite system like ATL's. The relational rule for one program
does not establish the equivalence of arbitrary optimizations, so comparing two different graphs
needs a correspondence between their computations ({ref "ir-and-compilers"}[IR and Compilers]).

# Verified Automatic Differentiation

Certigrad {Informal.citep certigrad2017}[] implements optimization over stochastic computation
graphs in Lean, with a machine-checked proof that the gradients it samples are unbiased estimates
of the true gradients. Work in programming languages gives semantics to differentiable languages
and proves AD transformations correct for whole calculi: {Informal.citet abadiplotkin2020}[],
{Informal.citet brunelmazzapagani2020}[], {Informal.citet huot2020}[] and
{Informal.citet krawiec2022}[]. {Informal.citet elliott2018}[] derives AD from a categorical
specification, and {Informal.citet radul2023}[] decompose reverse mode into linearization and
transposition. {Informal.citet lee2020}[] and {Informal.citet bolte2020}[] study what AD computes
at points where a function is not differentiable. [SciLean](https://github.com/lecopivo/SciLean)
develops scientific computing in Lean 4 and synthesizes derivatives by composition.

TorchLean proves derivative correctness against Mathlib's `fderiv` for checked graph execution over
$`\mathbb R`. `TypedGraph.jvpChecked_eq_fderiv` and `TypedGraph.vjpChecked_eq_fderiv` hold for a
proof graph that describes the operation data execution uses, at an input where every node's
derivative certificate holds (`Tape.GraphData.FDerivCorrectAt`). For nested dual numbers over
$`\mathbb R`, the theorems of `TorchLean.NN.Dual.Jet` show that each scalar operation computes the
jet of the composed function at every finite order. For a function that is $`n` times
continuously differentiable at the point, `Dual.Nested.tangent_jet` reads the tangents of its jet as
`iteratedFDeriv` applied to the directions. These are theorems about TorchLean graphs and their
operations rather than about a calculus, and a new primitive needs its own local derivative proof,
which `custom_op` takes as `hasDerivAt` ({ref "autograd-proofs"}[Autograd Proofs]). The
`OpDeriv` tactic synthesizes a pullback by composition, as SciLean's `fun_trans` does, but uses it
to check a backward map that is already written.

# Floating-Point Verification

{Informal.citet harrison1999}[] formalized IEEE floating-point arithmetic in HOL Light, and Flocq
{Informal.citep flocq2011}[] does so in Coq. Gappa {Informal.citep gappa2010}[], FPTaylor
{Informal.citep fptaylor2018}[] and Daisy {Informal.citep daisy2018}[] bound the roundoff error of
scalar expressions, VCFloat2 {Informal.citep vcfloat2024}[] does so inside Coq, and LAProof
{Informal.citep laproof2023}[] proves accuracy bounds for linear algebra programs in Coq. NumFuzz
{Informal.citep numfuzz2024}[] bounds rounding error with a type system, and Herbie
{Informal.citep herbie2015}[] rewrites expressions to improve their accuracy.

TorchLean takes its arithmetic from FloatLib, which provides executable IEEE formats
(`ExecFloat.Binary`) and a Flocq-style layer (`FloatLib.Floats.Formats.Flocq`). FloatLib's
`roundoff` command builds an error proof from the configured floating-point implementation itself,
so there is no separate expression language to keep in sync with the code. TorchLean adds the
tensor and graph level: `roundoff` rules for tensor operators, bounds for reductions
(`IEEE754.abs_fold_add_sub_le` for any order that covers the entries, `SumResult.enclosure` for
every summation tree and `IEEE754.abs_kernelEntry_sub_le` for the blocked dot product with fused
multiply-adds), and composition theorems for whole graphs, `RuntimeApprox.eval_approx` for the
forward pass and `NF.backprop_approx_graphData` for the reverse pass in the `NF` rounding model
({ref "runtime-approximation"}[Runtime Approximation]). Results about native `Float32` execution
rest on a stated contract. FloatLib's native theorems concern Lean's logical float model and don't
verify a compiler's floating-point instructions ({src "docs/FLOATS.md"}[`docs/FLOATS.md`]).

# Neural Network Verification

Reluplex {Informal.citep reluplex2017}[] and Marabou {Informal.citep marabou2019}[] decide
properties of piecewise-linear networks by SMT-style search, and AI2 {Informal.citep ai2018}[] and
DeepPoly {Informal.citep deeppoly2019}[] propagate abstract domains through the network. Interval
bound propagation {Informal.citep gowal2018}[], CROWN {Informal.citep crown2018}[], its extension to
general graphs in `auto_LiRPA` {Informal.citep autolirpa2020}[] and β-CROWN
{Informal.citep betacrown2021}[] propagate intervals and linear bounds, with branch and bound
{Informal.citep bunel2020}[] for complete verification, and {Informal.citet wongkolter2018}[]
relate linear relaxations to the convex outer adversarial polytope. A verifier's answer is only as
reliable as its implementation, and {Informal.citet jiarinard2020}[] showed that verifiers which
ignore floating-point error can be exploited. {Informal.citet isac2022}[] extend Marabou to produce
witnesses of unsatisfiability that can be checked independently, and
{Informal.citet desmartin2023}[] implement and specify a checker for such proofs in Imandra, with
exact real arithmetic.

TorchLean doesn't compete with these tools on scale. It proves soundness theorems for its own bound
propagation over registered operators: `Op.encloses_of_certFixpoint` for IBP certificates,
`CROWN.BoundRun.outputBox_encloses_of_run` for CROWN's backward bounds and
`Op.Alpha.encloses_of_run` for α-CROWN. For external results, `CROWNNode.check` decides a per-node
α-CROWN certificate for a chain of linear and ReLU layers by exact rational transfers, and
`FiniteArtifact.isAccepted_graph_sound` proves that the requested output inequalities of an
accepted certificate hold for every real input in the box, on the graph evaluated in real
arithmetic with the exact values of its binary32 parameters
({ref "certificates"}[Verification Certificates]). This is the division of labor of proof
production for Marabou: an untrusted tool searches and a small checker decides. The floating-point
gap remains a separate obligation here too, since the theorem is about real arithmetic and native
execution error has to be bounded separately ({src "docs/CROWN.md"}[`docs/CROWN.md`]).

# Differential Testing of ML Systems

CRADLE {Informal.citep cradle2019}[], LEMON {Informal.citep lemon2020}[] and Audee
{Informal.citep audee2020}[] run models on several frameworks or backends and report
inconsistencies. TensorFuzz {Informal.citep tensorfuzz2019}[] applies coverage-guided fuzzing to
neural networks, NNSmith {Informal.citep nnsmith2023}[] generates valid graphs to find bugs in deep
learning compilers, and FreeFuzz {Informal.citep freefuzz2022}[] fuzzes library APIs with inputs
mined from open-source code. In differential testing the oracle is another implementation.

In TorchLean the reference side is the IR's Lean semantics. The Python call
`torchlean.verify(model, *inputs, checks=("types", "compare"))` runs a captured artifact with the
reference runtime and compares the results with the framework's outputs, treating two NaNs as
equal unless `bitwise=True`. For a jaxpr whose reference XLA's CPU backend computed, a failed
comparison runs the program a second time as XLA's compiled CPU code computes it, where that is
exactly emulable.
If the second run reproduces every differing element, the failed check lists the XLA behaviors
that explain the difference, as advice. A passing check covers the supplied arguments only, and
the checks neither prove the frontend translation nor validate external kernels
({src "TorchLean/Verify/Capture.lean"}[`TorchLean/Verify/Capture.lean`]). TorchLean doesn't
generate test programs. The BugZoo examples formalize bug classes reported by CRADLE, LEMON and
public issues ({ref "bugzoo-catalog"}[BugZoo Catalog]). Along the way we have found bugs across
major libraries such as NVIDIA's, PyTorch, AWS, tinygrad, JAX and Python itself.

# Machine Learning in Lean

Besides Certigrad and SciLean, {Informal.citet hopfieldlean2025}[] formalize Hopfield networks and
Boltzmann machines in Lean 4. TorchLean is written in Lean 4 {Informal.citep lean4}[] on top of
Mathlib {Informal.citep mathlib2020}[] and FloatLib. Its typed tensors, training, autograd with its
`fderiv` theorems, the shared IR with its importers, kernel generation for NVIDIA and AMD GPUs,
roundoff analysis and bound propagation with certificate checking are parts of one library, so a
theorem in one part can be stated about the definitions another part runs.

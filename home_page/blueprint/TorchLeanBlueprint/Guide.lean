import VersoManual
import VersoBlueprint
import VersoBlueprint.Commands.Graph
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.FormalizationMap
import TorchLeanBlueprint.Guide.Ch1_Introduction.Overview
import TorchLeanBlueprint.Guide.Ch1_Introduction.Motivation
import TorchLeanBlueprint.Guide.Ch1_Introduction.API_Tour
import TorchLeanBlueprint.Guide.Ch1_Introduction.WhyFunctionalProgramming
import TorchLeanBlueprint.Guide.Ch1_Introduction.TheLeanLanguage
import TorchLeanBlueprint.Guide.Ch1_Introduction.TorchLeanVsPyTorch
import TorchLeanBlueprint.Guide.Ch1_Introduction.RunningExample
import TorchLeanBlueprint.Guide.Ch2_Frontend.TensorsAndShapes
import TorchLeanBlueprint.Guide.Ch2_Frontend.BuildingModels
import TorchLeanBlueprint.Guide.Ch2_Frontend.DataAndLoaders
import TorchLeanBlueprint.Guide.Ch2_Frontend.TrainingFromScratch
import TorchLeanBlueprint.Guide.Ch2_Frontend.TorchLeanAPI
import TorchLeanBlueprint.Guide.Ch2_Frontend.RunConfiguration
import TorchLeanBlueprint.Guide.Ch2_Frontend.CustomComputations
import TorchLeanBlueprint.Guide.Ch2_Frontend.BackendSelection
import TorchLeanBlueprint.Guide.Ch2_Frontend.AutogradWalkthrough
import TorchLeanBlueprint.Guide.Ch2_Frontend.ScientificForwardModels
import TorchLeanBlueprint.Guide.Ch2_Frontend.RuntimeAndAutograd
import TorchLeanBlueprint.Guide.Ch2_Frontend.PyTorchRoundtrip
import TorchLeanBlueprint.Guide.Ch3_Backend.GraphsAndIR
import TorchLeanBlueprint.Guide.Ch3_Backend.SpecLayer
import TorchLeanBlueprint.Guide.Ch3_Backend.Operators
import TorchLeanBlueprint.Guide.Ch3_Backend.OperatorSemantics
import TorchLeanBlueprint.Guide.Ch3_Backend.Sequential
import TorchLeanBlueprint.Guide.Ch3_Backend.IRAndCompilers
import TorchLeanBlueprint.Guide.Ch3_Backend.StableHLO
import TorchLeanBlueprint.Guide.Ch3_Backend.Floats
import TorchLeanBlueprint.Guide.Ch3_Backend.FloatingPointLiterature
import TorchLeanBlueprint.Guide.Ch3_Backend.GPUAndCUDA
import TorchLeanBlueprint.Guide.Ch3_Backend.ExternalToolsAndFFI
import TorchLeanBlueprint.Guide.Profiling
import TorchLeanBlueprint.Guide.Ch4_Verification.Verification
import TorchLeanBlueprint.Guide.Ch4_Verification.ProofSystems
import TorchLeanBlueprint.Guide.Ch4_Verification.AutogradProofs
import TorchLeanBlueprint.Guide.Ch4_Verification.RuntimeApproximation
import TorchLeanBlueprint.Guide.Ch4_Verification.AttentionRoundoff
import TorchLeanBlueprint.Guide.Ch4_Verification.LearningTheory
import TorchLeanBlueprint.Guide.Ch4_Verification.OptimizationTheory
import TorchLeanBlueprint.Guide.Ch4_Verification.SelfSupervisedTheory
import TorchLeanBlueprint.Guide.Ch4_Verification.ApproximationTheory
import TorchLeanBlueprint.Guide.Ch4_Verification.ClassicalMLProofs
import TorchLeanBlueprint.Guide.Ch4_Verification.ProbabilityAndGradients
import TorchLeanBlueprint.Guide.Ch4_Verification.ScientificMLVerification
import TorchLeanBlueprint.Guide.Ch4_Verification.FactorizationsCholeskyQR
import TorchLeanBlueprint.Guide.Ch4_Verification.Certificates
import TorchLeanBlueprint.Guide.Ch4_Verification.FP32Soundness
import TorchLeanBlueprint.Guide.Ch4_Verification.TwoStageWorkflows
import TorchLeanBlueprint.Guide.Ch5_Applications.ModernModels
import TorchLeanBlueprint.Guide.Ch5_Applications.ModelExamplesDeepDive
import TorchLeanBlueprint.Guide.Ch5_Applications.GenerativeModels
import TorchLeanBlueprint.Guide.Ch5_Applications.ReinforcementLearning
import TorchLeanBlueprint.Guide.Ch5_Applications.Widgets
import TorchLeanBlueprint.Guide.Ch5_Applications.BugZooCatalog
import TorchLeanBlueprint.Guide.Ch5_Applications.Examples
import TorchLeanBlueprint.Guide.Ch5_Applications.CLI
import TorchLeanBlueprint.Guide.Ch6_Conclusion.RelatedWork
import TorchLeanBlueprint.Guide.Ch6_Conclusion.Conclusion

open Verso.Genre Manual
open Informal

/-! The TorchLean guide: the book that includes every chapter and the theorem index. -/

#doc (Manual) "TorchLean" =>
%%%
shortTitle := "TorchLean"
tag := "torchlean"
%%%

TorchLean is a framework for tensor programming, machine learning and scientific computing in
Lean 4. We use it to write mathematical specifications, executable implementations and formal
proofs of ML algorithms in one language, from tensor algebra and automatic differentiation to
numerical analysis, GPU execution and neural network verification. A model is a Lean definition,
so the same definition can be evaluated, differentiated, lowered to a graph and stated in theorems.

Models don't have to be written in Lean to be studied with TorchLean. Computations captured from
PyTorch, JAX and StableHLO enter a common typed intermediate representation whose operators carry
mathematical semantics, shape rules, derivative rules and, where they are established,
floating-point error bounds. Each importer accepts a specified fragment of its source language, and
reasoning about an imported program applies to that fragment. Real-number semantics and executable
semantics are kept apart throughout: FloatLib supplies the IEEE 754 formats and rounding, so a
numerical result states which arithmetic it assumes. Kernels generated from Lean definitions run on
NVIDIA and AMD GPUs, and a proof about a generated expression covers that expression, not the GPU
compiler or the hardware.

The guide has fourteen chapters. Chapters 1 to 4 cover the library as an ML framework: tensors,
models, training and automatic differentiation. Chapters 5 to 9 treat the semantics of operators,
the intermediate representation and its importers, floating-point arithmetic, and GPU execution
with its profiling.
Chapters 10 and 11 develop verification and the mathematical foundations of machine learning, and
chapters 12 to 14 cover software bugs, applications and related work. The Formalization Map at the
end connects the main definitions and theorems to their Lean declarations.

All commands are run from the repository root. Readers new to Lean may also use
[*Functional Programming in Lean*](https://lean-lang.org/functional_programming_in_lean/),
[*Theorem Proving in Lean 4*](https://lean-lang.org/theorem_proving_in_lean4/), and
[*The Lean Language Reference*](https://lean-lang.org/doc/reference/latest/).

# Introduction and Motivation
%%%
file := "Introduction-and-Motivation"
tag := "ch-introduction"
%%%

This chapter introduces TorchLean's architecture and main abstractions and the reasons for
verifying ML software: implementations compute in finite precision, through compiler
transformations, approximate operators and hardware-specific kernels, while most of the
mathematical analysis of neural networks assumes exact arithmetic. It then gives a short tour of
the API, explains why models are pure functions with explicit state, and introduces enough Lean to
read the rest of the guide.

The last two pages compare TorchLean with PyTorch (APIs, semantics, state, typing and
differentiation) and develop a small regression model as a self-contained tutorial. Later chapters
use that model as an introductory example where it helps.

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.Overview}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.Motivation}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.API_Tour}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.WhyFunctionalProgramming}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.TheLeanLanguage}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.TorchLeanVsPyTorch}

{include 2 TorchLeanBlueprint.Guide.Ch1_Introduction.RunningExample}


# Tensor Programming
%%%
file := "Tensor-Programming"
tag := "ch-tensor-programming"
%%%

A TorchLean tensor `Tensor α s` has a scalar type `α` and a shape `s : Shape`. The `Storage`
typeclass abstracts how the elements of `α` are stored, so the same tensor operations work over
`Float`, the real numbers, FloatLib formats and other scalar types. Because the shape is part of
the type, the shape constraints of tensor operations are checked during elaboration.

This chapter covers the tensor type and its storage, indexing, broadcasting, reshaping and the
tensor algebra, and then the API built on them: functional operations, layers, losses and classical
models written directly as tensor programs.

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.TensorsAndShapes}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.TorchLeanAPI}


# Machine Learning and Training
%%%
file := "Machine-Learning-and-Training"
tag := "ch-machine-learning"
%%%

A TorchLean model is built from layers whose parameters are typed tensors, and training is a
function from one training state, the parameters together with the optimizer's state, to the next.
Keeping that state explicit lets us state what an optimizer step changes and what it leaves fixed.

This chapter covers the layer abstraction, model builders and parameter representation, datasets,
batching and preprocessing with their shape invariants, the training API and its optimizers, and
the run configuration: defaults, precision and execution backends.

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.BuildingModels}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.DataAndLoaders}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.TrainingFromScratch}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.RunConfiguration}


# Automatic Differentiation
%%%
file := "Automatic-Differentiation"
tag := "ch-automatic-differentiation"
%%%

Automatic differentiation in TorchLean computes Jacobian-vector products in forward mode and
vector-Jacobian products in reverse mode. Reverse mode records the computation on a tape, saves the
values each backward rule needs, and accumulates VJPs from the output back to the inputs.

This chapter defines both products, explains how TorchLean represents and composes them, and how the
runtime evaluates them on its tape. It then turns to the proofs: correctness of local derivative
rules, their composition, adjointness of the two modes and correctness at the level of whole graphs.
The last page applies the same machinery to differentiable scientific models.

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.AutogradWalkthrough}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.RuntimeAndAutograd}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.AutogradProofs}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.ScientificForwardModels}


# Mathematical Semantics of ML Operators
%%%
file := "Mathematical-Semantics-of-ML-Operators"
tag := "ch-operator-semantics"
%%%

TorchLean's operators are the constructors of one type, `TorchLean.Op`, indexed by the typed ports
of their inputs and outputs. Around each constructor the library collects its mathematical
specification, its shape and type rules, its executable semantics, its derivative rules, its
floating-point behavior and error bounds where they are established, its backend kernels and its
verification rules.

This chapter presents the specification layer, the operator table and the semantics of the
operators family by family. Its tables are generated from the library while the guide is built, so
every entry reports what the implementation provides.

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.SpecLayer}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.Operators}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.OperatorSemantics}


# Intermediate Representations and Compilers
%%%
file := "Intermediate-Representations-and-Compilers"
tag := "ch-ir-and-compilers"
%%%

TorchLean's graph IR is a list of nodes in evaluation order over the registered operators, with
typed ports, a checker that accepts exactly the well-formed graphs, and an evaluator. A model
written in Lean is lowered into it by recording a run, and `IR.lowerForward_eq_ok` states that the
lowered graph returns the recorded typed graph's value on every input.

This chapter describes the forward IR and how it differs from the typed differentiation graph and
the tape, the lowering of sequential models, and the typed programs, casts and control flow that
imported computations use. The IR is where framework-independent reasoning about ML computations
happens: a graph is analyzed the same way whether it was built in Lean or imported.

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.GraphsAndIR}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.Sequential}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.IRAndCompilers}


# PyTorch, JAX and StableHLO
%%%
file := "PyTorch-JAX-and-StableHLO"
tag := "ch-pytorch-jax-stablehlo"
%%%

Computations from existing frameworks enter TorchLean through importers into the common IR:
PyTorch programs through FX and ATen capture, JAX programs through their jaxprs, and StableHLO
modules as MLIR text or bytecode. Once imported, a computation can be evaluated with TorchLean's
reference semantics, compared against the framework's own execution, and analyzed with the same
theorems as a graph built in Lean.

This chapter covers computation capture from PyTorch and JAX, PyTorch state import and code export,
the StableHLO importer with its operator coverage and the places where it follows the StableHLO
specification rather than a framework, and the external tools and foreign-function boundaries whose
results Lean either checks or trusts.

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.PyTorchRoundtrip}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.StableHLO}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.ExternalToolsAndFFI}


# Floating-Point Arithmetic and Numerical Analysis
%%%
file := "Floating-Point-Arithmetic-and-Numerical-Analysis"
tag := "ch-floating-point"
%%%

Most analyses of neural networks assume exact real arithmetic, while implementations round after
every operation and add in an order chosen by the kernel. In binary32, $`(2^{25} + 1) - 2^{25}`
evaluated from left to right is `0`, so an error bound for a reduction depends on its order of
accumulation as well as on its format.

This chapter keeps the mathematical and the executable semantics apart. It covers IEEE formats and
rounding as FloatLib defines them, configurable precision, accumulation and reduction orders, the
propagation of rounding error through a network, approximation relations between a real-number
specification and its floating-point runtime, roundoff bounds for attention, and the exact scope
of the Float32 soundness results.

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.Floats}

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.FloatingPointLiterature}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.RuntimeApproximation}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.AttentionRoundoff}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.FP32Soundness}


# GPU Execution and Kernel Generation
%%%
file := "GPU-Execution-and-Kernel-Generation"
tag := "ch-gpu-and-kernels"
%%%

TorchLean generates GPU kernels from Lean definitions of scalar computations and compiles them at
run time, with NVRTC on NVIDIA GPUs and hipRTC on AMD GPUs, while LibTorch owns tensor storage and
its own native operations. A proof about a generated kernel expression relates it to its scalar
specification; the GPU compiler, the driver and the hardware remain outside the proof.

This chapter covers kernel generation and the relation between kernels and their specifications,
custom tensor computations and their GPU variants, and the backend planner that decides where each
operation runs, which operations a backend does not support, and how execution falls back. The
last page covers TorchLean's profiler. It records the steps, phases, operators and backward nodes
of a run on the CPU or on CUDA as spans, with device time from timed events on torch's stream, the
counts of native work and the static cost of each operator. The durations are measurements; the
way the profiler aggregates them into rows, shares and schedules is proved.

{include 2 TorchLeanBlueprint.Guide.Ch3_Backend.GPUAndCUDA}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.CustomComputations}

{include 2 TorchLeanBlueprint.Guide.Ch2_Frontend.BackendSelection}

{include 2 TorchLeanBlueprint.Guide.Profiling}


# Formal Verification and Certificates
%%%
file := "Formal-Verification-and-Certificates"
tag := "ch-verification"
%%%

Neural network verification establishes a property of a network's outputs at every input of a
region, not only at sampled inputs. Interval bound propagation and linear relaxations such as CROWN
bound the outputs over the whole region; a bound that separates the scores proves the property,
while a bound that is too loose proves nothing about it.

This chapter states the verification problem and covers these algorithms and the theorems behind
them, the proof systems and certificate representations TorchLean checks, the soundness of the
certificate checkers, two-stage workflows in which an external tool computes a certificate and Lean
checks it independently, and residual bounds for scientific ML models.

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.Verification}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.ProofSystems}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.Certificates}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.TwoStageWorkflows}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.ScientificMLVerification}


# Mathematical Foundations of Machine Learning
%%%
file := "Mathematical-Foundations-of-Machine-Learning"
tag := "ch-ml-foundations"
%%%

Besides properties of particular models, TorchLean formalizes mathematical results about learning
algorithms, stated for the same tensors and models the rest of the library runs. This chapter is
organized by area: differential privacy, robustness and algorithmic stability; first-order
optimizers, gradient descent as a contraction, smoothness and strong convexity; self-supervised
objectives; approximation by ReLU networks over the reals and in binary32; Hopfield dynamics, exact
ReLU network algebra and causality of state-space models; probabilistic identities for diffusion
noising and layer gradients; and the Cholesky and QR factorizations.

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.LearningTheory}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.OptimizationTheory}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.SelfSupervisedTheory}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.ApproximationTheory}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.ClassicalMLProofs}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.ProbabilityAndGradients}

{include 2 TorchLeanBlueprint.Guide.Ch4_Verification.FactorizationsCholeskyQR}


# Software Bugs and Case Studies
%%%
file := "Software-Bugs-and-Case-Studies"
tag := "ch-software-bugs"
%%%

Formalizing an operator states its intended behavior precisely enough that a discrepancy with an
implementation becomes a concrete counterexample. Comparing frameworks against TorchLean's
reference semantics, we have found bugs across major libraries such as NVIDIA's, PyTorch, AWS,
tinygrad, JAX and Python itself.

The BugZoo catalog in this chapter is organized by class of ML software bug. Each entry gives the
expected mathematical behavior, an executable reproducer and the Lean result, with the scope of its
guarantee, and the catalog marks which entries follow a public report and which are synthetic
examples of their class.

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.BugZooCatalog}


# Modern Architectures and Applications
%%%
file := "Modern-Architectures-and-Applications"
tag := "ch-applications"
%%%

This chapter applies the library to complete models: the main architecture families (residual
networks, vision and causal transformers, recurrent and state-space models, and Fourier neural
operators), end-to-end case studies, generative models (diffusion, autoencoders, VAEs, discrete
codes, GANs and masked autoencoding), and reinforcement learning with policies, value functions,
generalized advantage estimation and PPO. It also documents the interactive widgets, a reference of
worked calculations and the command-line interface.

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.ModernModels}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.ModelExamplesDeepDive}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.GenerativeModels}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.ReinforcementLearning}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.Widgets}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.Examples}

{include 2 TorchLeanBlueprint.Guide.Ch5_Applications.CLI}


# Conclusion and Research Directions
%%%
file := "Conclusion-and-Research-Directions"
tag := "ch-conclusion"
%%%

The last chapter compares TorchLean with existing work on ML compiler infrastructure, verified
compilers, formal semantics of tensor languages, verified automatic differentiation, floating-point
verification, neural network verification and differential testing of ML systems. It then
summarizes what TorchLean supports, the limits of its current verification coverage and the
research directions we find most interesting.

{include 2 TorchLeanBlueprint.Guide.Ch6_Conclusion.RelatedWork}

{include 2 TorchLeanBlueprint.Guide.Ch6_Conclusion.Conclusion}


# Formalization Map
%%%
number := false
%%%

The Formalization Map lists the main definitions and theorems of TorchLean by area. Each entry has
a Blueprint label, its Lean declaration and the statements it uses, with a link to its source. The
dependency graph after the map shows these dependencies between declarations; the imports between
whole Lean files are on the site's Graphs tab.

{include 2 TorchLeanBlueprint.FormalizationMap.Foundations}

{include 2 TorchLeanBlueprint.FormalizationMap.Numerics}

{include 2 TorchLeanBlueprint.FormalizationMap.Runtime}

{include 2 TorchLeanBlueprint.FormalizationMap.Backends}

{include 2 TorchLeanBlueprint.FormalizationMap.Verification}

{include 2 TorchLeanBlueprint.FormalizationMap.Applications}

{blueprint_graph}

{blueprint_bibliography}

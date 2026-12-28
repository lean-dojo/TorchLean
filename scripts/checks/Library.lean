/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

import Lean
import TorchLean.CUDA.Kernel.Emit.Source
import TorchLean.CUDA.Kernel.Map
import TorchLean.CUDA.LibTorch.MX
import TorchLean.NN.Attention.Adjoint
import TorchLean.NN.Attention.KVCache
import TorchLean.NN.Attention.PermutationEquivariance
import TorchLean.NN.Backend.Graph.Soundness
import TorchLean.NN.Backend.Session
import TorchLean.NN.Dual.Rule
import TorchLean.NN.Dual.Special
import TorchLean.NN.FDeriv.MLP
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Flow.Reals
import TorchLean.NN.IR.Order
import TorchLean.NN.IR.Program.Step
import TorchLean.NN.IR.ReducePrecision
import TorchLean.NN.IR.Table.Templates
import TorchLean.NN.IR.TangentEval
import TorchLean.NN.Layer.Attention.Correctness
import TorchLean.NN.LearningTheory.DifferentialPrivacy
import TorchLean.NN.LoRA
import TorchLean.NN.MoE
import TorchLean.NN.Models.Autoencoder
import TorchLean.NN.Models.Autoencoder.Sequential
import TorchLean.NN.Models.Classifier
import TorchLean.NN.Models.Diffusion.ForwardProcess.Gaussian
import TorchLean.NN.Models.Diffusion.ImageDDIM.Training
import TorchLean.NN.Models.Diffusion.Loss
import TorchLean.NN.Models.Diffusion.Samplers
import TorchLean.NN.Models.GAN.Loss
import TorchLean.NN.Models.GAN.Sequential
import TorchLean.NN.Models.GCN
import TorchLean.NN.Models.GCN.Sequential
import TorchLean.NN.Models.GMM
import TorchLean.NN.Models.HMM
import TorchLean.NN.Models.Hopfield.Convergence
import TorchLean.NN.Models.Hopfield.Dynamics
import TorchLean.NN.Models.KNN
import TorchLean.NN.Models.LogisticRegression
import TorchLean.NN.Models.NaiveBayes
import TorchLean.NN.Models.PCA
import TorchLean.NN.Models.RandomForest
import TorchLean.NN.Models.Recurrent.Stack.Correctness
import TorchLean.NN.Models.SVM
import TorchLean.NN.Models.T5
import TorchLean.NN.Models.Transformer
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.VAE.Autograd
import TorchLean.NN.Models.VAE.Elbo
import TorchLean.NN.Models.VQVAE.Loss
import TorchLean.NN.Norm.BatchNorm
import TorchLean.NN.Norm.LayerNorm.Eager
import TorchLean.NN.Norm.RMSNorm
import TorchLean.NN.NormalCDF
import TorchLean.NN.Op.BatchNorm
import TorchLean.NN.Op.Complex
import TorchLean.NN.Op.ComplexRound
import TorchLean.NN.Op.Conv
import TorchLean.NN.Op.Elementwise
import TorchLean.NN.Op.Fourier
import TorchLean.NN.Op.Frexp
import TorchLean.NN.Op.LayerNorm
import TorchLean.NN.Op.Order
import TorchLean.NN.Op.Piecewise
import TorchLean.NN.Op.Pool
import TorchLean.NN.Op.Power
import TorchLean.NN.Op.Reduce
import TorchLean.NN.Op.Rounding
import TorchLean.NN.Op.Scan
import TorchLean.NN.Op.Scatter
import TorchLean.NN.Op.Special
import TorchLean.NN.Optimizer.AdamW
import TorchLean.NN.Optimizer.GD.StrongConvexity
import TorchLean.NN.Optimizer.Muon.Equivariance
import TorchLean.NN.Optimizer.SOAP.Rotation
import TorchLean.NN.Optimizer.TensorOptimizer
import TorchLean.NN.RL.Bandits
import TorchLean.NN.RL.DQN.SoftUpdate
import TorchLean.NN.RL.Environment.Safety
import TorchLean.NN.RL.MDP.Bellman
import TorchLean.NN.RL.PolicyGradient.Real
import TorchLean.NN.RL.Replay.Capacity
import TorchLean.NN.RL.Search.Properties
import TorchLean.NN.RL.Tabular
import TorchLean.NN.RL.ValueLearning.Targets
import TorchLean.NN.Robustness.Empirical
import TorchLean.NN.StateSpace.Causality
import TorchLean.NN.Tactic.Converges
import TorchLean.NN.Tape.Lowering.BackwardDenseGraph
import TorchLean.NN.Tape.RealNode.MSE
import TorchLean.NN.Text.GPT2BPE.Merge
import TorchLean.NN.TypedGraph.GraphM.Programs
import TorchLean.NN.UniversalApproximation.CompactSet
import TorchLean.NN.UniversalApproximation.Rate
import TorchLean.NN.Widget.Docs
import TorchLean.NN.Widget.RL.PPO
import TorchLean.Tensor.AdjacentSwap.Adjoint
import TorchLean.Tensor.ConfiguredBinary.Order
import TorchLean.Tensor.Einops.Lowering.Einsum.Order
import TorchLean.Tensor.Einops.Lowering.Reduce.Mean
import TorchLean.Tensor.Factorization.RealSchur
import TorchLean.Tensor.Factorization.Solve
import TorchLean.Tensor.Layers.Normalization.GroupNorm
import TorchLean.Tensor.Layers.RealFFT.Complex
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Numeric.Frexp
import TorchLean.Tensor.Op.Bitcast
import TorchLean.Tensor.Op.Table.Compare
import TorchLean.Tensor.Reduce.BlockedDot
import TorchLean.Tensor.Reduce.FusedDot
import TorchLean.Tensor.Reduce.TreeError
import TorchLean.Tensor.Reduce.WideSum
import TorchLean.Tensor.Reduce.ZeroStart
import TorchLean.Tensor.Rep.Fiber.Product.DualNumber
import TorchLean.Tensor.Rep.Matrix
import TorchLean.Tensor.Special.Bessel
import TorchLean.Tensor.Special.Fn
import TorchLean.Tensor.Special.Gamma
import TorchLean.Tensor.Special.GammaCDF
import TorchLean.Tensor.Special.Hurwitz
import TorchLean.Tensor.Special.Zeta
import TorchLean.Tensor.Tactic.ReduceOrder
import TorchLean.Tensor.Tactic.Verify.Lowering
import TorchLean.Verify.Approximation.FloatInterval.Semantics
import TorchLean.Verify.CROWN.Conv.Affine
import TorchLean.Verify.CROWN.FlatBox.Refinement
import TorchLean.Verify.CROWN.FlatBox.Validity
import TorchLean.Verify.CROWN.LayerNorm.DerivativeEnclosure
import TorchLean.Verify.CROWN.MLP.Distillation
import TorchLean.Verify.CROWN.Op.Alpha
import TorchLean.Verify.CROWN.Op.BackwardRun
import TorchLean.Verify.CROWN.Op.ExecCert
import TorchLean.Verify.Capture.Error
import TorchLean.Verify.Certificate.CROWNNode
import TorchLean.Verify.Certificate.DecimalJSONFuel
import TorchLean.Verify.Certificate.FiniteArtifact.Semantics
import TorchLean.Verify.Coverage.Elementwise.Activation
import TorchLean.Verify.Coverage.Elementwise.Arithmetic
import TorchLean.Verify.Coverage.Elementwise.MulDivJet
import TorchLean.Verify.Coverage.Elementwise.Rounding
import TorchLean.Verify.Coverage.Elementwise.Selection
import TorchLean.Verify.Coverage.Elementwise.Sigmoid
import TorchLean.Verify.Coverage.Elementwise.Transcendental
import TorchLean.Verify.Coverage.Indexing.Masking
import TorchLean.Verify.Coverage.Indexing.Movement
import TorchLean.Verify.Coverage.Indexing.Reduction
import TorchLean.Verify.Coverage.Indexing.Signal
import TorchLean.Verify.Coverage.Layers.Attention
import TorchLean.Verify.Coverage.Layers.AttentionCallees
import TorchLean.Verify.Coverage.Layers.BatchNorm
import TorchLean.Verify.Coverage.Layers.Comparison
import TorchLean.Verify.Coverage.Layers.Convolution
import TorchLean.Verify.Coverage.Layers.LayerNorm
import TorchLean.Verify.Coverage.Layers.Linear
import TorchLean.Verify.Coverage.Layers.MultiheadAttention
import TorchLean.Verify.Coverage.Layers.Ordering
import TorchLean.Verify.Coverage.Layers.Pooling
import TorchLean.Verify.Coverage.Layers.Random
import TorchLean.Verify.Coverage.Layers.ScaledDotProductAttention
import TorchLean.Verify.Coverage.Layers.ScaledMatmul
import TorchLean.Verify.Coverage.Layers.Softmax
import TorchLean.Verify.Coverage.Layers.Structure
import TorchLean.Verify.Coverage.Losses.CrossEntropy
import TorchLean.Verify.Coverage.Losses.Distillation
import TorchLean.Verify.Coverage.Losses.Likelihood
import TorchLean.Verify.Coverage.Losses.Margin
import TorchLean.Verify.Coverage.Losses.Regression
import TorchLean.Verify.Coverage.Ordering
import TorchLean.Verify.Coverage.Pointwise.Arithmetic
import TorchLean.Verify.Coverage.Pointwise.Comparison
import TorchLean.Verify.Coverage.Pointwise.Rounding
import TorchLean.Verify.Coverage.Pointwise.Selection
import TorchLean.Verify.Coverage.Pointwise.Transcendental
import TorchLean.Verify.Coverage.Structure
import TorchLean.Verify.Coverage.TapeOperations
import TorchLean.Verify.Coverage.TensorComposites.Attention
import TorchLean.Verify.Coverage.TensorComposites.Embedding
import TorchLean.Verify.Coverage.TensorComposites.Loss
import TorchLean.Verify.Coverage.TensorComposites.Normalization
import TorchLean.Verify.Coverage.TensorComposites.Positional
import TorchLean.Verify.Coverage.TensorComposites.Routing
import TorchLean.Verify.Coverage.TensorComposites.Softmax
import TorchLean.Verify.Coverage.TensorOperations.Movement
import TorchLean.Verify.Coverage.TensorOperations.Reduction
import TorchLean.Verify.Coverage.TensorOperations.Window
import TorchLean.Verify.Coverage.Training
import TorchLean.Verify.Floats.IEEE754.BlockedDot
import TorchLean.Verify.Floats.IEEE754.Native
import TorchLean.Verify.Floats.IEEE754.Order
import TorchLean.Verify.Floats.IEEE754.WideSum
import TorchLean.Verify.Floats.IEEE754.ZeroStart
import TorchLean.Verify.Lyapunov
import TorchLean.Verify.Monotonicity.JSON
import TorchLean.Verify.NumericalCertificate.NumericalPolicy
import TorchLean.Verify.ODE
import TorchLean.Verify.Reveal.Bound
import TorchLean.Verify.Reveal.Command
import TorchLean.Verify.Robustness.LipschitzCertified
import TorchLean.Verify.Robustness.MLP
import TorchLean.Verify.RuntimeApprox.Graph.Eager
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.Binary32
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.FDeriv
import TorchLean.Verify.RuntimeApprox.RL.Checked
import TorchLean.Verify.RuntimeApprox.RL.Intervals
import TorchLean.Verify.RuntimeApprox.RL.PPORatio
import TorchLean.Verify.RuntimeApprox.RL.Rollout
import TorchLean.Verify.RuntimeApprox.Roundoff.Composites
import TorchLean.Verify.RuntimeApprox.Roundoff.Contractions
import TorchLean.Verify.RuntimeApprox.Roundoff.Convolution
import TorchLean.Verify.RuntimeApprox.Roundoff.CrossEntropy
import TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp
import TorchLean.Verify.RuntimeApprox.Roundoff.MulDiv
import TorchLean.Verify.RuntimeApprox.Roundoff.OnlineSoftmax
import TorchLean.Verify.RuntimeApprox.Roundoff.Operators
import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxAxes
import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay.Binary32
import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay.Bounds
import TorchLean.Verify.RuntimeApprox.TransformerBlock.Ops
import TorchLean.Verify.UniversalApproximation.Binary
import TorchLean.Verify.UniversalApproximation.BinaryMLP.Error
import TorchLeanExamples.BugZoo.AttentionMask
import TorchLeanExamples.BugZoo.AutogradDomain
import TorchLeanExamples.BugZoo.Broadcasting
import TorchLeanExamples.BugZoo.ConstantSlice
import TorchLeanExamples.BugZoo.IgnoredLabel
import TorchLeanExamples.BugZoo.KVCache
import TorchLeanExamples.BugZoo.LayerNormAxis
import TorchLeanExamples.BugZoo.RoPEPosition
import TorchLeanExamples.BugZoo.StableLoss
import TorchLeanExamples.BugZoo.Tokenizer
import TorchLeanExamples.DeepDives.Floats.GraphNumericalCertificate
import TorchLeanExamples.DeepDives.Floats.LibraryBugs
import TorchLeanExamples.DeepDives.Floats.LossBugs.FocalPower
import TorchLeanExamples.DeepDives.Floats.ProbBugs.SurvivalComplement
import TorchLeanExamples.DeepDives.Floats.RoundingBugs.SoftmaxSign
import TorchLeanExamples.DeepDives.Floats.Stable.Exp
import TorchLeanExamples.DeepDives.Floats.Stable.K3
import TorchLeanExamples.DeepDives.Floats.Stable.Variance
import TorchLeanExamples.DeepDives.Muon
import TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
import TorchLeanExamples.DeepDives.TensorOperations
import TorchLeanExamples.DeepDives.WidgetGallery
import TorchLeanExamples.Models.RL.GymnasiumRollout
import TorchLeanExamples.Models.RL.PPOGridWorld.View
import TorchLeanExamples.Models.Sequence.GPT2BlockBound
import TorchLeanExamples.Quickstart
import TorchLeanExamples.Quickstart.TypedTraining
import TorchLeanExamples.Reveal.Sum
import TorchLeanExamples.Runner
import TorchLeanExamples.Transcendentals
import TorchLeanExamples.Verification.CLI
import TorchLeanExamples.Verification.ODE.ArithParseLanguage
import TorchLeanExamples.Verification.RobustMLP
import TorchLeanTest.Suite
import TorchLeanTest.Tree.Suite

/-!
# Checks on the built libraries

`scripts/lake.sh lint` builds the libraries and then runs this file with `lean`. Its imports reach
every module under `TorchLean/`, `TorchLeanExamples/` and `TorchLeanTest/` but the roots of the
other executables, and `scripts/checks/dependency_audit.py` fails when they miss one. It reaches
the test modules through `TorchLeanTest.Suite`, the root of the test executable, and
`TorchLeanTest.Tree.Suite`, the device checks of `tree_tests`, which together import each of
them. A module does not import the private theorems of the modules it reads, nor the bodies of
their definitions that are not exposed, so this file is not a module.

## The environment linters

The environment linters of Batteries and Mathlib (`#lint`) run over every declaration of the
modules under `TorchLean/`: missing docstrings, simp lemmas whose left-hand side simp rewrites
first, unused arguments and `have`s, instances that never apply, and the rest of the default set
but `structureInType`, which in Lean 4.37 fails on a structure with private fields: it looks up
their projections by public names. A deliberate exception carries `nolint` with its reason.

## The axiom check

It runs `Lean.collectAxioms`, the function behind `#print axioms`, on every theorem of the imported
modules under those directories, including private theorems and the ones Lean generates, such as
equation lemmas and the auxiliary theorems of a definition's proofs. It fails unless each depends on
at most `propext`, `Classical.choice` and `Quot.sound`.

## The coverage check

It reads the declarations of the modules under `TorchLean/`, the libraries other than the examples
and the tests, and the routes that `#roundoff_coverage` analyzed in any imported module. It fails
unless every public operator specification (`TorchLean.VJPOp`) among those declarations and every
public function among them that records a node on a CPU tape and returns the node's id or the ids of
its outputs is registered with `#roundoff_coverage`, every constructor of `TorchLean.Op` at which
`TorchLean.Op.isRuleAdmissible` does not reduce to `false` has an equation lemma among them named
after `TorchLean.Op.rule?` and the constructor, as `TorchLean.Op.rule?_relu`, whose statement after
its binders, each a variable of the constructor's attributes, the scalar or an instance from which
synthesis builds the rule's instances, of the class of one of them or of a capability that
`TorchLean.Op.Capabilities` holds, equates the rule at that constructor and at the instances that
synthesis finds with a value of `Option` built by `some` or `none` in which that rule does not
occur, and a route analyzed for the configured scalar when at some case of its attributes one of its
ports holds the model's scalar (`TorchLean.Port.Kind.isScalar`) and its rules there do not say that
they compute on no numbers (`TorchLean.Op.Rule.numerical`), as those of `Op.bitcast` do, and every
`op_cert` certificate of the imported modules speaks about a route of its operator: an analyzed
route, the gradient of one of its value inputs or its tangent, or for a `forward` certificate, which
`op_cert` checked to be an equation whose left side applies the operator, its forward map. Every
`derivative` certificate must have passed the check of `op_cert` against `TorchLean.DerivCert`, the
operator's forward and pullback at a point. The gradient of every value input of a constructor with
a rule must also have such a certificate under `TorchLean/` in all the value inputs of the
constructor together that leaves each of its arguments a distinct variable, an element at the scalar
and a proof the constructor takes excepted, unless its rules say that their backward is a surrogate
(`TorchLean.Op.Rule.surrogate`), as that of `Op.straightThrough`. The check reads a flag at every
rule that `TorchLean.Op.rule?` can give at a scalar and capabilities that are variables, through
each case of the matches its arm is stuck on (`ruleFlags`), and a rule whose flag it cannot read
keeps the obligation. A role attribute, an explicit argument that the input ports read and that
`#roundoff_coverage` takes through its constructors (as the exponent of `Op.pow`, frozen or live),
is sampled at each constructor, and a certificate that fixes it there covers those samples alone. An
operator whose rule has an alias rule, for two inputs that are one node (a route `alias backward`),
must have a `prepared` certificate under `TorchLean/` that states its pullback over `ℝ` as
`TorchLean.Op.maximum_alias_pullback` does, under no premise and with no variable but the
attributes, the inputs and the cotangent of that pullback: at inputs that are distinct variables but
one variable at its two positions, with every input flagged and a cotangent of variables, it sends
the sum of the two contributions of the backward there to the first position and nothing to the
second, the pullback of the diagonal map. The structure `TorchLean.Op.AliasRule` ties its pullback
to no backward, since at a rounded scalar the one contribution it sends is not the rounded sum of
the two the backward sends. A constructor whose input ports are mapped from a list attribute is read
at each length `TorchLean.Roundoff.attributeChoices` takes, as `Op.special` at the one, two and
three orders its family fixes and `Op.cat` at the sample of two sizes, and one whose input ports
depend on a `Nat` attribute in a way that does not reduce to a list is read at the two least values
its premises admit (`tableConstructor.natSamples`), as `Op.mulDivJet` at the orders `2` and `3`. At
an attribute of an inductive family with indices that is not a proof, as the special function of
`Op.special`, the check takes each member of the family the attribute's type admits and finds the
certificates that claim nothing there, as one of their premises is `False` after its binders. Such a
premise still holds where the types of its binders are empty, so those certificates state only that
case, as a tensor without entries. Some certificate must claim something at each member, and those
of each gradient at some member. The message counts the `derivative` certificates under
`TorchLean/`, those of them without domain premises, and the gradients. A lowering of a whole graph
to a tape returns the tape and the values of the graph's nodes, not node ids, and needs no
registration. The routes that record one generated theorem must describe it alike (status,
reference, budget, premises, caveats, primitive theorems, use of IEEE, assumed contracts and arms),
and no two generated theorems may have one statement. Its message counts the outcomes for the
configured scalar.

An `enclosure` certificate, of the form that `op_cert` checks (`TorchLean.Tensor.Op.Cert`), speaks
about the range transfer of the graph numerical certificate. At a sample of each constructor for
each constructor of its attributes, such as the reduction of a pooling, the check reduces
`NumericalCertificate.rangeTransfer?` and the `source` field of its entry at a node of the operator,
and fails when they do not reduce or when an operator with an `enclosure` certificate has no
transfer that derives the node's range from its parents. Its message counts the operators whose
transfer derives a range, those of them with an `enclosure` certificate, and names the others. -/

open Lean Meta Elab Command

run_cmd do
  let env ← getEnv
  if env.header.isModule then
    throwError "the axiom check reads private theorems, which a module does not import: run it \
      in a file that is not a module"
  let standard := #[``propext, ``Classical.choice, ``Quot.sound]
  let roots := [`TorchLean, `TorchLeanExamples, `TorchLeanTest]
  let mut modules : Nat := 0
  let mut theorems : Nat := 0
  let mut offenders := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    unless roots.any (·.isPrefixOf module) do continue
    let mut declared := 0
    for name in data.constNames do
      let some (.thmInfo _) := env.find? name | continue
      declared := declared + 1
      let axioms ← collectAxioms name
      unless axioms.all standard.contains do
        offenders := offenders.push m!"{name} ({module}): {axioms}"
    if declared > 0 then
      modules := modules + 1
      theorems := theorems + declared
  unless offenders.isEmpty do
    throwError m!"theorems with axioms other than propext, Classical.choice and Quot.sound:\n\
      {MessageData.joinSep offenders.toList "\n"}"
  logInfo m!"the {theorems} theorems of {modules} modules depend on at most propext, \
    Classical.choice and Quot.sound"

namespace CoverageCheck

/-- The roots of the modules whose declarations the coverage check reads. -/
def coverageRoots : List Name := [`TorchLean]

/-- Whether `name` is declared in an imported module under `coverageRoots`. -/
def isInCoverageRoots (env : Environment) (name : Name) : Bool :=
  match env.getModuleIdxFor? name with
  | some index => coverageRoots.any (·.isPrefixOf env.header.moduleNames[index.toNat]!)
  | none => false

/-- The position a route speaks about: the input of a gradient, the output of a value or a
tangent, `0` for the only one. -/
def routePosition (route : TorchLean.Roundoff.RouteName) : Nat :=
  route.position?.getD 0

/-- Which fields of `TorchLean.Op.Rule` a certificate's statement reads. -/
structure RuleFields where
  /-- The statement reads the rule's forward map. -/
  forward : Bool
  /-- The statement reads the rule's backward map. -/
  backward : Bool
  /-- The statement reads the rule's `prepare`, the node it builds from the inputs. -/
  prepare : Bool
  /-- The statement reads the rule's forward-mode map. -/
  jvp : Bool
  /-- The statement reads the rule's alias rule, for two inputs that are one node. -/
  aliasRule : Bool

/-- The fields of `TorchLean.Op.Rule` that `type` projects, by projection function or by index. -/
def ruleFields (type : Expr) : MetaM RuleFields := do
  let fields := getStructureFields (← getEnv) ``TorchLean.Op.Rule
  let reads (projection : Name) : Bool :=
    (type.find? fun e => e.isAppOf projection ||
      match e with
      | .proj owner position _ => owner == ``TorchLean.Op.Rule &&
        fields[position]? == some (Name.mkSimple projection.getString!)
      | _ => false).isSome
  return { forward := reads ``TorchLean.Op.Rule.forward,
           backward := reads ``TorchLean.Op.Rule.backward,
           prepare := reads ``TorchLean.Op.Rule.prepare, jvp := reads ``TorchLean.Op.Rule.jvp?,
           aliasRule := reads ``TorchLean.Op.Rule.alias? }

/-- Whether a certificate whose statement reads `fields`, about the inputs `inputs` (every input
when empty), speaks about the route `route`: a tangent when it reads the forward-mode map, a
prepared gradient of one of `inputs` when it reads `prepare`, a dense gradient of one of them when
it reads the backward map alone, a forward value when it reads the forward map alone, and the value
or the contribution of the alias rule when it reads the alias rule. -/
def speaksAbout (fields : RuleFields) (inputs : List Nat) (route : TorchLean.Roundoff.RouteName) :
    Bool :=
  let input := inputs.isEmpty || inputs.contains (routePosition route)
  match route.kind with
  | .jvp => fields.jvp
  | .prepared | .preparedAlone => fields.prepare && input
  | .backward => !fields.jvp && !fields.prepare && fields.backward && input
  | .forward => !fields.jvp && !fields.prepare && !fields.backward && fields.forward
  | .aliasForward | .aliasBackward => fields.aliasRule
  | _ => false

/-- The public definitions declared under `coverageRoots` whose type satisfies `test`, sorted by
name. -/
def publicDefinitions (test : Expr → MetaM Bool) : MetaM (Array Name) := do
  let env ← getEnv
  let mut found := #[]
  for (name, info) in env.constants.toList do
    unless info matches .defnInfo _ do continue
    unless isInCoverageRoots env name do continue
    if isPrivateName name || name.isInternalDetail || (← isProjectionFn name) then continue
    if ← test info.type then found := found.push name
  return found.qsort (·.toString < ·.toString)

/-- Whether `type`, after its binders, is an operator specification. -/
def isOperatorType (type : Expr) : MetaM Bool :=
  forallTelescope type fun _ result => return result.isAppOf ``TorchLean.VJPOp

/-- Whether `type` is that of a function that records a node on a CPU tape: it mentions
`TorchLean.SomeTensor`, and after its binders it is the extended tape and the node's id, a `Nat`,
or the ids of the node's outputs, a `TorchLean.Port.Outs` of `Nat`, possibly as a `Result`. A
lowering of a whole graph returns the values of the graph's nodes instead. -/
def isTapeConstructor (type : Expr) : MetaM Bool := do
  unless (type.find? (·.isConstOf ``TorchLean.SomeTensor)).isSome do return false
  unless ← TorchLean.Roundoff.isTapeRecording type do return false
  forallTelescope type fun _ result => do
    let result ← whnfR result
    let result := if result.isAppOfArity ``Except 2 then result.appArg! else result
    let id := result.appArg!
    if (← whnfR id).isConstOf ``Nat then return true
    unless id.isAppOf ``TorchLean.Port.Outs do return false
    lambdaTelescope id.getAppArgs[0]! fun _ reference => return (← whnfR reference).isConstOf ``Nat

/-- A constructor of the operator table at one length of each list attribute that its ports are
mapped from (`TorchLean.Roundoff.attributeChoices`) and at one value of each `Nat` attribute that
its ports depend on (`tableConstructor.natSamples`), with fresh variables for its other attributes
and every element at the scalar, as `#roundoff_coverage` analyzes it. -/
structure TableSample where
  /-- The `Nat` attributes taken at a value, each with its numeral, as `k 2`. -/
  fixed : List (Name × String)
  /-- The lengths of the list attributes, as `two sizes`, none for a constructor without such an
  attribute. -/
  label : List TorchLean.Roundoff.AttributeChoice
  /-- Whether `TorchLean.Op.isRuleAdmissible` reduces to `false` at it. -/
  ruleless : Bool
  /-- Whether at some case of its attributes (`atCases`) one of its ports holds the model's scalar
  (`holdsScalar`) and its rules there do not say that they compute on no numbers
  (`TorchLean.Op.Rule.numerical`, read by `rulesSayAt`). -/
  numerical : Bool
  /-- Whether its rules say at each case of its attributes that their backward is a surrogate
  (`TorchLean.Op.Rule.surrogate`, read by `rulesSay`). -/
  surrogate : Bool
  /-- The gradient routes of its value inputs: `backward` for one input, `backward k` for the
  input at position `k`. -/
  gradients : Array TorchLean.Roundoff.RouteName
  /-- The constructors of the inductive families among its attributes (`familyMembers`), each with
  the certificates that claim something at it (`claimsNothingAt`). -/
  members : Array (Name × Array Name)
  /-- The certificates whose operator unifies with the sample (`statesAt`): all of them but those
  at another constructor of a role attribute (`roleAttributes`). -/
  matching : Array Name

/-- Whether `e` is the rule `TorchLean.Op.rule?` at the constructor `operator`. -/
def isRuleOf (operator : Name) (e : Expr) : Bool :=
  e.isAppOf ``TorchLean.Op.rule? && e.getAppNumArgs > 0 &&
    e.getAppArgs.back!.getAppFn.constName? == some operator

/-- The variables of the pattern `e`, in order: `e` itself if it is a variable, those of its fields
if it reduces to a constructor applied to patterns, and none if it is no pattern. -/
partial def patternVariables (e : Expr) : MetaM (Option (Array Expr)) := do
  if e.isFVar then return some #[e]
  let e ← whnf e
  let some (.ctorInfo info) := (← getEnv).find? (e.getAppFn.constName?.getD .anonymous) |
    return none
  unless e.getAppNumArgs == info.numParams + info.numFields do return none
  let mut found := #[]
  for field in e.getAppArgs[info.numParams:] do
    let some inner ← patternVariables field | return none
    found := found ++ inner
  return some found

/-- The variables that the instance `inst` is built from, as weak-head reduction at the current
transparency (`whnf`) shows them: none if it mentions none, `inst` itself if it reduces to a
variable, those of its fields if it reduces to a constructor, as a record of capabilities and each
option in it do, and every variable it mentions otherwise. A wrapper that `whnf` unfolds to `c`
contributes only `c`, so an instance built from `c` and `e` by a function that returns `c` is built
from `c` alone. A term that `whnf` leaves applied, as a wrapper irreducible at that transparency,
or leaves a function, as a field whose value is a lambda, contributes every variable it mentions,
so the result may hold a variable that the instance does not read. -/
partial def equatesRule.instanceVariables (inst : Expr) : MetaM (Array Expr) := do
  unless inst.hasFVar do return #[]
  let inst ← whnf inst
  if inst.isFVar then return #[inst]
  if let some (.ctorInfo info) := (← getEnv).find? (inst.getAppFn.constName?.getD .anonymous) then
    if inst.getAppNumArgs == info.numParams + info.numFields then
      let mut found := #[]
      for field in inst.getAppArgs[info.numParams:] do
        found := found ++ (← instanceVariables field)
      return found
  return (collectFVars {} inst).fvarIds.map mkFVar

/-- The variables of the arguments `args` of an operator, in order, if they are independent
patterns: each one a pattern (`patternVariables`), and no variable in two places among them. A
constructor in a pattern selects a case, as `TorchLean.Op.NumericElement.scalar`; a repeated
variable or a term that reduces to no constructor, as a numeral or `s ++ s`, ties arguments together
and selects no case. -/
def independentPatternVariables? (args : Array Expr) : MetaM (Option (Array Expr)) := do
  let mut seen : Array Expr := #[]
  for arg in args do
    let some found ← patternVariables arg | return none
    for bound in found do
      if seen.contains bound then return none
      seen := seen.push bound
  return some seen

/-- Whether the statement `type` is, after its binders, an equation of the rule at the constructor
`operator` with `none` or with `some` of a rule written out by `TorchLean.Op.Rule.mk`, as that of
`TorchLean.Op.rule?_relu` is. The operator's arguments are independent patterns
(`independentPatternVariables?`). The rule does not occur in the value, no binder's type mentions
`TorchLean.Op.rule?`, each of the rule's instances is the one synthesis finds from the binders, and
every binder is a variable of those patterns, the scalar, or an instance, of a class that the rule
reads at the scalar (`readClasses`), from which synthesis builds those instances
(`equatesRule.instanceVariables`), as `[Rounding α]` in `TorchLean.Op.rule?_floor`. So the
statement assumes nothing but the rule's arguments and the scalar's classes, a premise only as an
argument of the constructor, and they determine the value; a premise read only inside a term that
stands for an instance, an instance other than the scalar's own, an instance of another class, or
one from which synthesis does not build the rule's instances makes the statement no equation
lemma. -/
def equatesRule (operator : Name) (type : Expr) : MetaM Bool :=
  forallTelescope type fun binders body => do
    let some (_, lhs, rhs) := body.eq? | return false
    if ← binders.anyM fun binder => do
        return ((← inferType binder).find? (·.isConstOf ``TorchLean.Op.rule?)).isSome then
      return false
    let states (rule value : Expr) : MetaM Bool := do
      unless isRuleOf operator rule && !(value.find? (isRuleOf operator)).isSome do return false
      let arguments := rule.getAppArgs
      let some attributes ← independentPatternVariables? arguments.back!.getAppArgs |
        return false
      -- The scalar and its instances, before the ports `ins` and `outs` and the operator.
      let (scalar, instances) := (arguments[0]!, arguments.extract 1 (arguments.size - 3))
      let mut built := #[]
      for inst in instances do
        let some found ← synthInstance? (← inferType inst) | return false
        unless ← isDefEq inst found do return false
        built := built ++ (← equatesRule.instanceVariables found)
      let classes ← readClasses scalar instances
      let isAssumable (binder : Expr) : MetaM Bool := do
        if attributes.contains binder || binder == scalar then return true
        let type ← inferType binder
        pure (built.contains binder) <&&> classes.anyM (withReducible <| isDefEq · type)
      unless ← binders.allM isAssumable do return false
      return value.isAppOfArity ``Option.none 1 ||
        value.isAppOfArity ``Option.some 2 && value.appArg!.isAppOf ``TorchLean.Op.Rule.mk
    states lhs rhs <||> states rhs lhs
where
  /-- The classes that the rule reads at the scalar `scalar` through its instances `instances`:
  those of the instances, and those of the capabilities that `TorchLean.Op.Capabilities` holds,
  each as an option, as `Rounding α`. -/
  readClasses (scalar : Expr) (instances : Array Expr) : MetaM (Array Expr) := do
    let record := mkApp (mkConst ``TorchLean.Op.Capabilities.mk) scalar
    let capabilities ← forallTelescope (← inferType record) fun fields _ =>
      fields.mapM fun field => do
        let type ← inferType field
        return if type.isAppOfArity ``Option 1 then type.appArg! else type
    return (← instances.mapM inferType) ++ capabilities

/-- Whether the theorems `lemmas`, each the last component of its name under `TorchLean.Op` with
its statement, hold an equation lemma of the constructor `operator`: named `rule?_` and the
constructor, alone or followed by `_` and more, and equating its rule (`equatesRule`). -/
def hasEquationLemma (lemmas : List (String × Expr)) (operator : Name) : MetaM Bool :=
  let stem := s!"{(``TorchLean.Op.rule?).getString!}_{operator.getString!}"
  lemmas.anyM fun (name, type) =>
    if name == stem || name.startsWith (stem ++ "_") then equatesRule operator type
    else pure false

/-! `hasEquationLemma` on fixtures: the equation of `relu` is one of `relu`, and is none of
`sigmoid` under the name of `sigmoid`; under the name of `relu`, statements that are no equation of
its rule with a value (`True`, that its rule is `some`, that its rule is itself) are none, and so is
its equation under a longer name. So are those that assume what they state: that its rule is
`some r` for an `r` it is assumed to be, and its equation under itself as a premise; and those
under a premise or a variable that the rule does not read: its equation and the equation of its
rule with `none` under `False`, and its equation at an unused variable of `Empty`; and that its rule
is `none` at a capability instance that a proof of `False` gives, a premise that the rule reads
only inside that instance, and its equation at the capabilities of the scalar with the first one
dropped, an instance that synthesis does not find; and, at the capabilities passed through a
function that drops its second argument, which are built from the capabilities alone
(`equatesRule.instanceVariables`), that its rule is `none` at an instance of `Inhabited Empty` as
that argument, a class that the rule does not read, and its equation at an instance of `Rounding`
there, an instance that synthesis does not build the capabilities from. -/
run_meta do
  let relu := ``TorchLean.Op.relu
  let sigmoid := ``TorchLean.Op.sigmoid
  let equation := (← getConstInfo ``TorchLean.Op.rule?_relu).type
  let (isSome, itself, assumed, premised, (absurd, vacuous), empty, instanced, recapped, kept,
      unread) ← forallTelescope equation fun binders body => do
    let some (_, rule, value) := body.eq? | throwError "{``TorchLean.Op.rule?_relu} is no equation"
    let isSome ← mkForallFVars binders (← mkEq (← mkAppM ``Option.isSome #[rule]) (toExpr true))
    let ruleType ← inferType value.appArg!
    let assumed ← withLocalDeclD `r ruleType fun r => do
      let statement ← mkEq rule (← mkSome ruleType r)
      withLocalDeclD `h statement fun h => mkForallFVars (binders ++ #[r, h]) statement
    let premised ← withLocalDeclD `h body fun h => mkForallFVars (binders.push h) body
    let absurd ← withLocalDeclD `h (mkConst ``False) fun h => do
      let none ← mkNone (← inferType value.appArg!)
      return (← mkForallFVars (binders.push h) body,
        ← mkForallFVars (binders.push h) (← mkEq rule none))
    let empty ← withLocalDeclD `e (mkConst ``Empty) fun e => mkForallFVars (binders.push e) body
    let some capabilities := rule.getAppArgs[3]? |
      throwError "{``TorchLean.Op.rule?_relu} applies the rule to no capability instance"
    let instanced ← withLocalDeclD `h (mkConst ``False) fun h => do
      let witness ← mkAppOptM ``False.elim #[some (← inferType capabilities), some h]
      let none ← mkNone (← inferType value.appArg!)
      mkForallFVars ((binders.erase capabilities).push h)
        ((← mkEq rule none).replaceFVar capabilities witness)
    let parts ← (getStructureFields (← getEnv) ``TorchLean.Op.Capabilities).mapM
      (mkProjection capabilities ·)
    let some first := parts[0]? | throwError "{``TorchLean.Op.Capabilities} has no field"
    let dropped := mkAppN (mkApp (mkConst ``TorchLean.Op.Capabilities.mk) rule.getAppArgs[0]!)
      (parts.set! 0 (← mkNone (← inferType first).appArg!))
    let recapped ← mkForallFVars binders
      (← mkEq (mkAppN rule.getAppFn (rule.getAppArgs.set! 3 dropped)) value)
    let keeping (unused value : Expr) : MetaM Expr :=
      withLocalDecl `e .instImplicit unused fun e => do
        let keep ← withLocalDeclD `c (← inferType capabilities) fun c =>
          withLocalDeclD `x unused fun x => mkLambdaFVars #[c, x] c
        let kept := mkApp2 keep capabilities e
        unless (← equatesRule.instanceVariables kept) == #[capabilities] do
          throwError "the coverage check: {kept} is built from more than {capabilities}"
        mkForallFVars (binders.push e)
          (← mkEq (mkAppN rule.getAppFn (rule.getAppArgs.set! 3 kept)) value)
    let kept ← keeping (← mkAppM ``Inhabited #[mkConst ``Empty])
      (← mkNone (← inferType value.appArg!))
    let unread ← keeping (← mkAppM ``TorchLean.Rounding #[rule.getAppArgs[0]!]) value
    return (isSome, ← mkForallFVars binders (← mkEq rule rule), assumed, premised, absurd, empty,
      instanced, recapped, kept, unread)
  unless ← hasEquationLemma [("rule?_relu", equation)] relu do
    throwError "the coverage check: {``TorchLean.Op.rule?_relu} is no equation lemma of {relu}"
  for (label, lemmas, operator) in [
      ("rule?_relu_unrelated, True", [("rule?_relu_unrelated", mkConst ``True)], relu),
      ("rule?_relu_isSome, that its rule is some", [("rule?_relu_isSome", isSome)], relu),
      ("rule?_relu, that its rule is itself", [("rule?_relu", itself)], relu),
      ("rule?_relu, that its rule is an assumed rule", [("rule?_relu", assumed)], relu),
      ("rule?_relu, its equation under itself", [("rule?_relu", premised)], relu),
      ("rule?_relu, its equation under False", [("rule?_relu", absurd)], relu),
      ("rule?_relu_vacuous, that its rule is none under False",
        [("rule?_relu_vacuous", vacuous)], relu),
      ("rule?_relu, its equation at a variable of Empty", [("rule?_relu", empty)], relu),
      ("rule?_relu_vacuous, that its rule is none at a capability that False gives",
        [("rule?_relu_vacuous", instanced)], relu),
      ("rule?_relu, its equation at the scalar's capabilities but the first",
        [("rule?_relu", recapped)], relu),
      ("rule?_relu_vacuous, that its rule is none at capabilities dropping Inhabited Empty",
        [("rule?_relu_vacuous", kept)], relu),
      ("rule?_relu, its equation at capabilities dropping an instance of Rounding",
        [("rule?_relu", unread)], relu),
      ("rule?_relux, the equation of relu", [("rule?_relux", equation)], relu),
      ("rule?_sigmoid, the equation of relu", [("rule?_sigmoid", equation)], sigmoid)] do
    if ← hasEquationLemma lemmas operator then
      throwError "the coverage check: {label} counts as an equation lemma of {operator}"

/-- Whether `equation` states the pullback of the alias rule of the constructor `operator` over `ℝ`,
at arguments of the operator that are independent patterns (`independentPatternVariables?`): one
side is the pullback of the node that the alias rule prepares from inputs that are variables among
`binders`, one variable at its two positions, with every input flagged, at a cotangent of
variables, all of them distinct but that one; the other side sends the sum of the two
contributions of the rule's backward at those inputs and that cotangent to the first position and
nothing to the second. Every binder is a variable of the operator's arguments, an input or a part of
the cotangent, so that the statement assumes nothing but them; a binder read only elsewhere, as in
the proof that the rule or its alias rule exists, makes it state no pullback. -/
def statesAliasPullback (operator : Name) (binders : Array Expr) (equation : Expr) :
    MetaM Bool := do
  let some (_, lhs, rhs) := equation.eq? | return false
  let states (pullback sent : Expr) : MetaM Bool := do
    unless pullback.isAppOfArity ``TorchLean.Op.Prepared.pullback 6 do return false
    let node := pullback.appFn!.appArg!
    let cotangent := pullback.appArg!
    unless node.isAppOfArity ``TorchLean.Op.AliasRule.prepare 8 do return false
    let aliasRule := node.appFn!.appFn!.appArg!
    let inputs := node.appFn!.appArg!
    unless node.appArg!.isAppOf ``TorchLean.Port.Flags.all do return false
    unless aliasRule.isAppOfArity ``Option.get 3 do return false
    let coalesced := aliasRule.appFn!.appArg!
    unless coalesced.isAppOfArity ``TorchLean.Op.Rule.alias? 5 do return false
    let rule := coalesced.appArg!
    unless rule.isAppOfArity ``Option.get 3 do return false
    let ruleOption := rule.appFn!.appArg!
    unless isRuleOf operator ruleOption && ruleOption.getAppArgs[0]!.isConstOf ``Real do
      return false
    let some attributes ← independentPatternVariables? ruleOption.getAppArgs.back!.getAppArgs |
      return false
    let position (field : Name) : MetaM (Option Nat) := do
      evalNat (← whnf (← mkAppM ``Fin.val #[← mkAppM field #[aliasRule]]))
    let some first ← position ``TorchLean.Op.AliasRule.first | return false
    let some second ← position ``TorchLean.Op.AliasRule.second | return false
    let components := (pairComponents inputs).dropLast
    let some shared := components[first]? | return false
    let others := components.zipIdx.filterMap fun (input, k) =>
      if k == first || k == second then none else some input
    let fresh := shared :: others ++ (pairComponents cotangent).dropLast
    unless isTupleOfVariables binders inputs && isTupleOfVariables binders cotangent &&
        components[second]? == some shared && fresh.eraseDups.length == fresh.length do
      return false
    unless binders.all fun binder => attributes.contains binder || fresh.contains binder do
      return false
    let backward ← mkAppM ``TorchLean.Op.Rule.backward #[rule, inputs, cotangent]
    let contribution (k : Nat) : MetaM Expr := do
      let mut part := backward
      for _ in [0:k] do part ← mkAppM ``Prod.snd #[part]
      mkAppM ``Prod.fst #[part]
    let sent := pairComponents sent
    let (some summed, some nothing) := (sent[first]?, sent[second]?) | return false
    unless summed.isAppOfArity ``Option.some 2 && nothing.isAppOfArity ``Option.none 1 do
      return false
    let sum := summed.appArg!
    unless sum.isAppOfArity ``HAdd.hAdd 6 do return false
    let (left, right) := (sum.appFn!.appArg!, sum.appArg!)
    let (atFirst, atSecond) := (← contribution first, ← contribution second)
    (isDefEq left atFirst <&&> isDefEq right atSecond) <||>
      (isDefEq left atSecond <&&> isDefEq right atFirst)
  states lhs rhs <||> states rhs lhs
where
  /-- The components of the nested pair `e` written out, up to its last component that is no
  pair. -/
  pairComponents : Expr → List Expr
    | .app (.app (.app (.app (.const ``Prod.mk _) _) _) first) rest => first :: pairComponents rest
    | e => [e]
  /-- Whether the components of the nested pair `e`, written out to its last component `()`, are
  variables among `binders`. -/
  isTupleOfVariables (binders : Array Expr) (e : Expr) : Bool :=
    let components := pairComponents e
    components.getLast?.any (fun last => last.isConstOf ``Unit.unit || last.isAppOf ``PUnit.unit) &&
      components.dropLast.all binders.contains

/-- The conjuncts of `e`. -/
partial def conjuncts (e : Expr) : List Expr :=
  match e.and? with
  | some (left, right) => conjuncts left ++ conjuncts right
  | none => [e]

/-- Whether the statement `type` has, after binders none of which is a premise, a conjunct that
states the pullback of the alias rule of the constructor `operator` at those binders
(`statesAliasPullback`), as that of `TorchLean.Op.maximum_alias_pullback` does, so that the
statement assumes nothing but its variables. -/
def certifiesAlias (operator : Name) (type : Expr) : MetaM Bool :=
  forallTelescope type fun binders body => do
    if ← binders.anyM isProof then return false
    (conjuncts body).anyM (statesAliasPullback operator binders)

/-! `certifiesAlias` on fixtures: the statement of `TorchLean.Op.maximum_alias_pullback` certifies
the alias rule of `maximum` and not that of `minimum`; that the alias rule of `maximum` is itself,
and that the pullback it prepares is itself, read the alias rule and certify nothing. Neither does
its statement at a cotangent that is the input, nor under the premise that the two are equal, nor
at an unused variable of `Empty`, nor at a variable of `Empty` that only the proof that the alias
rule exists reads. -/
run_meta do
  let maximum := ``TorchLean.Op.maximum
  let statement := (← getConstInfo ``TorchLean.Op.maximum_alias_pullback).type
  unless ← certifiesAlias maximum statement do
    throwError "the coverage check: {``TorchLean.Op.maximum_alias_pullback} certifies no alias \
      rule of {maximum}"
  let itself (head : Name) : MetaM Expr := forallTelescope statement fun binders body => do
    let some part := body.find? (·.isAppOf head)
      | throwError "{``TorchLean.Op.maximum_alias_pullback} reads no {head}"
    mkForallFVars binders (← mkEq part part)
  let aliasItself ← itself ``TorchLean.Op.Rule.alias?
  let pullbackItself ← itself ``TorchLean.Op.Prepared.pullback
  let (diagonal, premised, empty, witnessed) ← forallTelescope statement fun binders body => do
    let (some cotangent, some input) := (binders.back?, binders.pop.back?)
      | throwError "{``TorchLean.Op.maximum_alias_pullback} has no input and cotangent"
    let diagonal ← mkForallFVars binders.pop (body.replaceFVar cotangent input)
    let premised ← withLocalDeclD `h (← mkEq cotangent input) fun h =>
      mkForallFVars (binders.push h) body
    let empty ← withLocalDeclD `e (mkConst ``Empty) fun e => mkForallFVars (binders.push e) body
    let some extraction := body.find? fun part =>
        part.isAppOfArity ``Option.get 3 && part.appFn!.appArg!.isAppOf ``TorchLean.Op.Rule.alias?
      | throwError "{``TorchLean.Op.maximum_alias_pullback} reads no alias rule"
    let witnessed ← withLocalDeclD `e (mkConst ``Empty) fun e => do
      let witness ← mkAppOptM ``Empty.elim #[some (← inferType extraction.appArg!), some e]
      mkForallFVars (binders.push e) <| body.replace fun part =>
        if part == extraction then some (mkApp extraction.appFn! witness) else none
    return (diagonal, premised, empty, witnessed)
  for (label, type, operator) in [
      ("the statement of maximum_alias_pullback", statement, ``TorchLean.Op.minimum),
      ("that the alias rule is itself", aliasItself, maximum),
      ("that the alias pullback is itself", pullbackItself, maximum),
      ("the statement at a cotangent that is the input", diagonal, maximum),
      ("the statement under a cotangent equal to the input", premised, maximum),
      ("the statement at a variable of Empty", empty, maximum),
      ("the statement at a variable of Empty that the alias rule's proof reads", witnessed,
        maximum)] do
    if ← certifiesAlias operator type then
      throwError "the coverage check: {label} certifies the alias rule of {operator}"

/-- The constructors of the inductive family `type` that have that type, each applied to new
metavariables for its parameters and fields, when `type` has indices, as the special functions of
two arguments are the constructors of `SpecialFn 2`. -/
def familyMembers (type : Expr) : MetaM (Array (Name × Expr)) := do
  let type ← whnfR type
  let .const typeName _ := type.getAppFn | return #[]
  let some (.inductInfo info) := (← getEnv).find? typeName | return #[]
  if info.numIndices == 0 then return #[]
  info.ctors.toArray.filterMapM fun constructor => do
    let value ← mkConstWithFreshMVarLevels constructor
    let (fields, _, result) ← forallMetaTelescope (← inferType value)
    return if ← isDefEq result type then some (constructor, mkAppN value fields) else none

/-- Whether the occurrence of the rule in the certificate `certificate` of `operator` unifies with
the operator `op`, as a certificate at the live exponent of `Op.pow` does not with the frozen
one. -/
def statesAt (operator certificate : Name) (op : Expr) : MetaM Bool :=
  withNewMCtxDepth do
    let (_, _, body) ←
      forallMetaTelescope (← inferType (← mkConstWithFreshMVarLevels certificate))
    let some ruleApp := body.find? (isRuleOf operator) | return false
    isDefEq ruleApp.getAppArgs.back! op

/-- Whether the certificate `certificate` of `operator` claims nothing at the operator `op`: its
occurrence of the rule unifies with `op`, and then one of its premises is `False` after its
binders, as the premise that every tuple of entries lies in an empty smooth domain. Such a premise
holds only where the types of its binders are empty, as for inputs without entries. -/
def claimsNothingAt (operator certificate : Name) (op : Expr) : MetaM Bool :=
  withNewMCtxDepth do
    let (locals, _, body) ←
      forallMetaTelescope (← inferType (← mkConstWithFreshMVarLevels certificate))
    let some ruleApp := body.find? (isRuleOf operator) | return false
    unless ← isDefEq ruleApp.getAppArgs.back! op do return false
    locals.anyM fun premise => do
      let type ← instantiateMVars (← inferType premise)
      unless ← isProp type do return false
      forallTelescope type fun _ conclusion => return (← whnf conclusion).isConstOf ``False

/-- The cases of `e` if it is a match or a recursor stuck on its discriminants or major premise:
the alternatives or minor premises, each a function of the fields of its case and of the arguments
the match or recursor is applied to, as the equation that `match h : b with` passes on. -/
def stuckCases? (e : Expr) : MetaM (Option (Array Expr)) := do
  if let some app ← matchMatcherApp? e then return some app.alts
  let .const name _ := e.getAppFn | return none
  let some (.recInfo info) := (← getEnv).find? name | return none
  unless e.getAppNumArgs > info.getMajorIdx do return none
  let first := info.numParams + info.numMotives
  return some (e.getAppArgs.extract first (first + info.numMinors))

/-- The flags at the field `field` of `TorchLean.Op.Rule` of the rules that `rule`, a value of
`Option`, can be: none for `none`, the field of the rule for `some`, and for a match or a recursor
stuck on its discriminants (`stuckCases?`), as an arm of `TorchLean.Op.rule?` that reads a
capability, those of all its cases. The result is `none` if some rule or flag does not reduce to a
constructor. -/
partial def ruleFlags (field : Name) (rule : Expr) : MetaM (Option (Array Bool)) := do
  let rule ← whnf rule
  if rule.isAppOfArity ``Option.none 1 then return some #[]
  if rule.isAppOfArity ``Option.some 2 then
    let flag ← whnf (← mkProjection rule.appArg! field)
    return if flag.isConstOf ``Bool.true then some #[true]
      else if flag.isConstOf ``Bool.false then some #[false] else none
  let some cases ← stuckCases? rule | return none
  let mut flags := #[]
  for case in cases do
    let more ← forallTelescopeReducing (← inferType case) fun fields _ =>
      ruleFlags field (case.beta fields)
    let some more := more | return none
    flags := flags ++ more
  return some flags

/-- Whether every rule that `TorchLean.Op.rule?` can give the operator `op`, at a scalar and
capabilities that are variables, has `value` at the field `field` of `TorchLean.Op.Rule`
(`ruleFlags`), and there is such a rule. -/
def rulesSayAt (op : Expr) (field : Name) (value : Bool) : MetaM Bool := do
  let rule ← mkConstWithFreshMVarLevels ``TorchLean.Op.rule?
  forallBoundedTelescope (← inferType rule) (some 4) fun scalar _ => do
    let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return false
    let some flags ← ruleFlags field (mkAppN rule (scalar ++ #[ins, outs, op])) | return false
    return !flags.isEmpty && flags.all (· == value)

/-- Whether `holds` is true at each case (`every`), or at some case, of the operator `op` with the
attributes from position `start` on that are variables of a type that
`TorchLean.Roundoff.splitConstructors?` splits taken through each constructor, as the target side
of `bitcast`, which no input port reads. -/
def atCases (every : Bool) (holds : Expr → MetaM Bool) (op : Expr) (start : Nat) :
    Nat → MetaM Bool
  | 0 => holds op
  | fuel + 1 => do
    let arguments := op.getAppArgs
    for h : position in [start:arguments.size] do
      let argument := arguments[position]
      unless argument.isFVar do continue
      let domain ← inferType argument
      let some constructors ← TorchLean.Roundoff.splitConstructors? domain | continue
      let type ← whnfR domain
      let atConstructor (name : Name) : MetaM Bool := do
        let some (.ctorInfo info) := (← getEnv).find? name | return !every
        let head := mkAppN (.const name type.getAppFn.constLevels!)
          (type.getAppArgs.extract 0 info.numParams)
        forallTelescope (← inferType head) fun fields _ =>
          atCases every holds (op.replaceFVar argument (mkAppN head fields)) (position + 1) fuel
      return ← if every then constructors.allM atConstructor else constructors.anyM atConstructor
    holds op

/-- Whether the rules of the operator `op` say `value` at the field `field` at each case of its
attributes (`atCases`, `rulesSayAt`). -/
def rulesSay (op : Expr) (field : Name) (value : Bool) : MetaM Bool :=
  atCases true (rulesSayAt · field value) op 0 op.getAppNumArgs

/-- The sorts of the ports of the list `ports`, each `none` where a port's sort does not reduce to
a constructor, and none where the list does not reduce to its constructors. -/
def portSorts (ports : Expr) : MetaM (Array (Option Expr)) := do
  let ports ← try TorchLean.Roundoff.portList ports catch _ => pure #[]
  ports.mapM fun port => do
    try return some (← TorchLean.Roundoff.portParts port).1 catch _ => return none

/-- Whether one of the ports of the operator `op` holds the model's scalar
(`TorchLean.Port.Kind.isScalar`). A port whose sort does not reduce to a constructor, and a list
of ports that does not reduce to its constructors, hold none. -/
def holdsScalar (op : Expr) : MetaM Bool := do
  let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return false
  ((← portSorts ins) ++ (← portSorts outs)).anyM fun dtype => do
    let some dtype := dtype | return false
    return (← whnf (mkApp (mkConst ``TorchLean.Port.Kind.isScalar) dtype)).isConstOf ``Bool.true

/-- The constructor `operator` of the operator table, applied as `op` to the variables
`attributes` at the values `fixed` and the lengths `label`, as `TableSample` reads it, with the
certificates of `certificates` that claim something at each member of a family among its
attributes that are not proofs. -/
def tableSample (operator : Name) (certificates : Array Name) (fixed : List (Name × String))
    (label : List TorchLean.Roundoff.AttributeChoice) (op : Expr)
    (attributes : Array Expr) : Term.TermElabM TableSample := do
  let rule ← whnf (← mkAppM ``TorchLean.Op.isRuleAdmissible #[op])
  let #[ins, _] := (← whnf (← inferType op)).getAppArgs |
    throwError "the coverage check: {operator} is not an operator"
  let inputs ← portSorts ins
  let mut gradients := #[]
  for h : position in [:inputs.size] do
    if inputs[position].any (TorchLean.Port.isScalarAt · ``TorchLean.Port.Role.value) then
      gradients := gradients.push
        { kind := .backward, position? := if inputs.size == 1 then none else some position }
  let mut members := #[]
  for binder in attributes do
    if ← isProof binder then continue
    for (member, value) in ← familyMembers (← inferType binder) do
      let atMember := op.replaceFVar binder value
      members := members.push (member,
        ← certificates.filterM fun c => return !(← claimsNothingAt operator c atMember))
  let computes (op : Expr) : MetaM Bool := do
    return (← holdsScalar op) && !(← rulesSayAt op `numerical false)
  let numerical ← atCases false computes op 0 op.getAppNumArgs
  return { fixed, label, ruleless := rule.isConstOf ``Bool.false, numerical,
           surrogate := ← rulesSay op `surrogate true, gradients, members,
           matching := ← certificates.filterM (statesAt operator · op) }

/-- The values that the coverage check takes for the explicit `Nat` attributes of the registered
operator `constant` that a list of its ports depends on where `TorchLean.Roundoff.portList` reads
no list, as the order `k` of `Op.mulDivJet`, whose inputs are `List.replicate (3 * 2 ^ k) _`: the
two least values below `16` at which every premise about the attribute alone decides to `true`,
`2` and `3` for `2 ≤ k`. Each result gives one value to each such attribute; an attribute without
such a value stays a variable. -/
def tableConstructor.natSamples (constant : Expr) : MetaM (List (List (Name × Nat))) := do
  forallTelescope (← inferType constant) fun attributes type => do
    let unread ← (← whnf type).getAppArgs.filterM fun ports => do
      try
        discard <| TorchLean.Roundoff.portList ports
        pure false
      catch _ => pure true
    let mut samples : List (List (Name × Nat)) := [[]]
    for binder in attributes do
      let declaration ← binder.fvarId!.getDecl
      unless declaration.binderInfo.isExplicit do continue
      unless (← whnfR declaration.type).isConstOf ``Nat do continue
      unless unread.any (·.containsFVar declaration.fvarId) do continue
      let premises ← attributes.filterM fun premise => do
        let premiseType ← inferType premise
        return (← isProp premiseType) && premiseType.containsFVar declaration.fvarId &&
          !premiseType.hasAnyFVar (· != declaration.fvarId)
      let values ← (List.range 16).filterM fun value => premises.allM fun premise => do
        let statement := (← inferType premise).replaceFVar binder (toExpr value)
        try return (← whnfD (← mkDecide statement)).isConstOf ``Bool.true catch _ => return false
      if values.isEmpty then continue
      samples := samples.flatMap fun sample =>
        (values.take 2).map fun value => sample ++ [(declaration.userName, value)]
    return samples

/-! `tableConstructor.natSamples` on fixtures: `Op.mulDivJet`, whose inputs are
`List.replicate (3 * 2 ^ k) _` under the premise `2 ≤ k`, is read at `k = 2` and at `k = 3`;
`Op.cat`, whose inputs are mapped from a list, and `Op.relu` at no value. -/
run_meta do
  let fixtures : List (Name × List (List (Name × Nat))) := [
    (``TorchLean.Op.mulDivJet, [[(`k, 2)], [(`k, 3)]]), (``TorchLean.Op.cat, [[]]),
    (``TorchLean.Op.relu, [[]])]
  for (operator, expected) in fixtures do
    let samples ← tableConstructor.natSamples (← mkConstWithFreshMVarLevels operator)
    unless samples == expected do
      throwError "the coverage check: tableConstructor.natSamples reads {operator} at \
        {samples}, not {expected}"

/-- The binder positions of the explicit attributes of the constructor `operator` that occur in its
list of input ports, of a type that `#roundoff_coverage` takes through its constructors
(`TorchLean.Roundoff.splitConstructors?`): attributes the roles of its ports are mapped from, as
the exponent of `Op.pow`, frozen or live. -/
def roleAttributes (operator : Name) : MetaM (Array Nat) := do
  forallTelescope (← getConstInfo operator).type fun binders type => do
    let some ins := (← whnf type).getAppArgs[0]? | return #[]
    let mut found := #[]
    for h : position in [:binders.size] do
      let declaration ← binders[position].fvarId!.getDecl
      unless declaration.binderInfo.isExplicit && ins.containsFVar declaration.fvarId do continue
      if (← TorchLean.Roundoff.splitConstructors? declaration.type).isSome then
        found := found.push position
    return found

/-- The choices of `TorchLean.Roundoff.attributeChoices` at each way of taking the role attributes
of `operator` (`roleAttributes`) through their constructors, as `#roundoff_coverage` takes them. -/
def roleChoices (operator : Name)
    (choices : List (List (Nat × TorchLean.Roundoff.AttributeChoice))) :
    MetaM (List (List (Nat × TorchLean.Roundoff.AttributeChoice))) := do
  let roles ← roleAttributes operator
  forallTelescope (← getConstInfo operator).type fun binders _ => do
    let mut choices := choices
    for position in roles do
      let domain ← inferType binders[position]!
      let some constructors ← TorchLean.Roundoff.splitConstructors? domain | continue
      let ways ← TorchLean.Roundoff.constructorPaths domain constructors
      choices := choices.flatMap fun choice => ways.map fun (path, labels) =>
        choice ++ [(position, .constructor path labels)]
    return choices

/-- The constructor `operator` of the operator table as `TableSample` reads it, at each value of
the `Nat` attributes that its ports depend on (`tableConstructor.natSamples`) and each choice of
lengths of the list attributes that its ports are mapped from and of constructors of its role
attributes (`roleChoices`), with the certificates of `certificates` that claim something at each
member of a family among its attributes. -/
def tableConstructor (operator : Name) (certificates : Array Name) :
    Term.TermElabM (Array TableSample) := do
  let constant ← mkConstWithFreshMVarLevels operator
  let choices ← roleChoices operator
    (← TorchLean.Roundoff.attributeChoices constant (constructors := false))
  let values ← tableConstructor.natSamples constant
  (values.flatMap fun value => choices.map (value, ·)).toArray.mapM fun (value, choice) =>
    TorchLean.Roundoff.withAttributes constant choice
      (fixed := value.toArray.map fun (name, n) => (name, Syntax.mkNumLit (toString n)))
      (tableSample operator certificates (value.map fun (name, n) => (name, toString n))
        (choice.map (·.2)))

/-- Whether `NumericalCertificate.rangeTransfer?` reduces to `some` at a node of the operator
`op` with an entry whose `source` field reduces to `false`, so that the transfer derives the node's
range from its parents: `none` when `rangeTransfer?` does not reduce to a constructor, or reduces to
`some` and the `source` field does not. -/
def derivesRange? (op : Expr) : MetaM (Option Bool) := do
  let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return none
  let ports := mkApp (mkConst ``List [0]) (mkConst ``TorchLean.Port)
  let opOf (i o : Expr) := mkApp2 (mkConst ``TorchLean.Op) i o
  let inner := mkApp4 (mkConst ``Sigma.mk [0, 0]) ports
    (.lam `outs ports (opOf ins (.bvar 0)) .default) outs op
  let operator := mkApp4 (mkConst ``Sigma.mk [0, 0]) ports
    (.lam `ins ports (mkApp2 (mkConst ``Sigma [0, 0]) ports
      (.lam `outs ports (opOf (.bvar 1) (.bvar 0)) .default)) .default) ins inner
  withLocalDeclD `inputs (mkApp (mkConst ``Array [0]) (mkConst ``TorchLean.IR.Ref)) fun inputs => do
    let node := mkApp2 (mkConst ``TorchLean.IR.Node.op) operator inputs
    let transfer ← whnf (mkApp (mkConst ``TorchLean.NumericalCertificate.rangeTransfer?) node)
    if transfer.isAppOf ``Option.none then return some false
    unless transfer.isAppOf ``Option.some do return none
    let source ← whnf
      (mkApp (mkConst ``TorchLean.NumericalCertificate.TransferEntry.source) transfer.appArg!)
    if source.isConstOf ``Bool.true then return some false
    if source.isConstOf ``Bool.false then return some true
    return none

/-- The scalar elements. An operand whose element is a constructor argument, as those of `add`,
is a value port exactly at the scalar element. -/
def scalarElements : List Name :=
  [``TorchLean.Op.Element.scalar, ``TorchLean.Op.NumericElement.scalar]

/-- Whether the statement `type` leaves every argument of the constructor `operator` a variable at
its occurrence of the rule, no two the same, a proof the constructor takes, an element at the
scalar and a constructor at a role attribute (`roleAttributes`) excepted. A certificate at a
constructor of a role attribute covers the samples at that constructor alone (`statesAt`). -/
def fixesNoArgument (operator : Name) (type : Expr) : MetaM Bool := do
  let proofs ← forallTelescope (← getConstInfo operator).type fun binders _ =>
    binders.mapM fun binder => do isProp (← inferType binder)
  let roles ← roleAttributes operator
  let env ← getEnv
  forallTelescope type fun locals body => do
    let some ruleApp := body.find? (isRuleOf operator) | return false
    let arguments := (ruleApp.getAppArgs.back!.getAppArgs.zip proofs).zipIdx.filterMap
      fun ((argument, proof), position) =>
        if proof || scalarElements.any argument.isConstOf ||
            roles.contains position && argument.getAppFn.constName?.any env.isConstructor then
          none
        else some argument
    return arguments.all (fun a => a.isFVar && locals.contains a) &&
      arguments.toList.eraseDups.length == arguments.size

run_cmd do
  let env ← getEnv
  if env.header.isModule then
    throwError "the coverage check reads the bodies of definitions that are not exposed, which a \
      module does not import: run it in a file that is not a module"
  -- The routes of every imported module, wherever the registrations sit.
  let mut entries : Array TorchLean.Roundoff.CoverageEntry := #[]
  for module in env.header.moduleNames do
    let some index := env.getModuleIdx? module | continue
    entries := entries ++ PersistentEnvExtension.getModuleEntries
      TorchLean.Roundoff.coverageExtension env index
  let registered := entries.foldl (fun names entry => names.insert entry.operator) NameSet.empty
  let mut problems : Array String := #[]
  -- The routes that record one generated theorem describe it alike, and no two generated
  -- theorems have one statement.
  let mut described : Std.HashMap Name TorchLean.Roundoff.CoverageEntry := {}
  let mut statements : Std.HashMap Expr Name := {}
  for entry in entries do
    if entry.evidence.isAnonymous then continue
    match described[entry.evidence]? with
    | some first =>
      unless first.status == entry.status && first.reference == entry.reference &&
          first.budgetSize == entry.budgetSize && first.premiseCounts == entry.premiseCounts &&
          first.caveats == entry.caveats && first.primitives == entry.primitives &&
          first.usesIEEE == entry.usesIEEE && first.functions == entry.functions &&
          first.propagations == entry.propagations do
        problems := problems.push s!"the {entry.routeText} route of {entry.operator} \
          ({entry.scalar}, {entry.mode}) describes {entry.evidence} otherwise than the \
          {first.routeText} route of {first.operator}"
    | none =>
      described := described.insert entry.evidence entry
      let some info := env.find? entry.evidence | continue
      if let some other := statements[info.type]? then
        problems := problems.push s!"the generated theorems {other} and {entry.evidence} have \
          one statement"
      statements := statements.insert info.type entry.evidence
  let specifications ← liftTermElabM <| publicDefinitions isOperatorType
  let recorders ← liftTermElabM <| publicDefinitions isTapeConstructor
  for name in specifications ++ recorders do
    unless registered.contains name do
      problems := problems.push s!"{name} is not registered with #roundoff_coverage"
  let some (.inductInfo table) := env.find? ``TorchLean.Op |
    throwError "the coverage check: no operator table"
  -- The equation lemmas are named after the rule function, as `TorchLean.Op.rule?_relu` after
  -- `TorchLean.Op.rule?`.
  let rule := ``TorchLean.Op.rule?
  let stem := rule.getString! ++ "_"
  let lemmas := env.constants.toList.filterMap fun (name, info) =>
    match name, info with
    | .str space last, .thmInfo _ =>
      if space == rule.getPrefix && last.startsWith stem && isInCoverageRoots env name then
        some (last, info.type)
      else none
    | _, _ => none
  let configured := entries.filter fun entry =>
    entry.scalar == "configured" && entry.route.isSome
  let mut certified : Nat := 0
  let mut positions : Nat := 0
  let mut canonical : Nat := 0
  let mut unconditional : Nat := 0
  let mut aliases : Nat := 0
  let mut surrogates : Nat := 0
  let mut ranged : Array Name := #[]
  let mut unenclosed : Array Name := #[]
  for operator in table.ctors do
    -- An enclosure certificate speaks about a range transfer that derives a node's range.
    let derives ← liftTermElabM do
      let constant ← mkConstWithFreshMVarLevels operator
      (← TorchLean.Roundoff.attributeChoices constant).mapM
        fun choice => TorchLean.Roundoff.withAttributes constant choice fun op _ =>
          derivesRange? op
    if derives.contains none then
      problems := problems.push s!"{operator}: NumericalCertificate.rangeTransfer? or the \
        source field of its entry does not reduce at a node of it"
    let enclosures := (TorchLean.Op.certificates env operator).filter (·.kind == `enclosure)
    if derives.contains (some true) then
      ranged := ranged.push operator
      if enclosures.isEmpty then unenclosed := unenclosed.push operator
    else
      for entry in enclosures do
        problems := problems.push s!"{operator}: the enclosure certificate {entry.certificate} \
          belongs to no range transfer that derives a node's range"
    -- Every derivative certificate passed the check of `op_cert`. Those declared under
    -- `coverageRoots` count, and the ones that fix no argument may cover the gradients.
    let mut candidates : Array (Name × RuleFields × List Nat) := #[]
    for entry in TorchLean.Op.certificates env operator do
      unless entry.kind == `derivative do continue
      let some checked := TorchLean.Op.derivEntry? env entry.certificate |
        problems := problems.push s!"{operator}: the derivative certificate \
          {entry.certificate} did not pass the check of op_cert"
      unless isInCoverageRoots env entry.certificate do continue
      canonical := canonical + 1
      if checked.premises.isEmpty then unconditional := unconditional + 1
      let type := (← getConstInfo entry.certificate).type
      if ← liftTermElabM <| fixesNoArgument operator type then
        candidates := candidates.push
          (entry.certificate, ← liftTermElabM <| ruleFields type, checked.varying)
    let samples ← liftTermElabM <| tableConstructor operator (candidates.map (·.1))
    let gradients := samples.foldl (fun all sample => sample.gradients.foldl
      (fun all route => if all.contains route then all else all.push route) all) #[]
    let short := operator.getString!
    let rows := configured.filter (·.operator == operator)
    unless samples.all (·.ruleless) do
      unless ← liftTermElabM <| hasEquationLemma lemmas operator do
        problems := problems.push s!"{operator} has no equation lemma {rule}_{short}: a theorem \
          of that name, or that name followed by `_`, equating its rule"
      if samples.any (·.numerical) && rows.isEmpty then
        problems := problems.push s!"{operator} has a port of scalars and no route analyzed for \
          the configured scalar"
    -- The routes of the rows, apart from the attributes they are analyzed at.
    let routes := (rows.filterMap (·.route)).foldl (fun routes route =>
      let route := { route with fixed := [], choice := [] }
      if routes.contains route then routes else routes.push route) gradients
    let mut aliasCertified := false
    for entry in TorchLean.Op.certificates env operator do
      certified := certified + 1
      if entry.kind == `forward then continue
      let fields ← liftTermElabM <| ruleFields (← getConstInfo entry.certificate).type
      unless fields.jvp || routes.any (speaksAbout fields entry.inputs) do
        problems := problems.push s!"{operator}: the certificate {entry.certificate} speaks \
          about no route"
      if entry.kind == `prepared && fields.aliasRule && isInCoverageRoots env entry.certificate &&
          (← liftTermElabM <| certifiesAlias operator (← getConstInfo entry.certificate).type) then
        aliasCertified := true
    -- An alias rule, which the routes `alias backward` record, states its pullback in a
    -- `prepared` certificate (`certifiesAlias`): its structure ties it to no backward.
    if routes.any (·.kind == .aliasBackward) then
      aliases := aliases + 1
      unless aliasCertified do
        problems := problems.push s!"{operator}: its alias rule has no prepared certificate \
          under TorchLean/ that states its pullback at one node"
    -- At each sample with a rule whose backward is no surrogate, the certificates in all the
    -- value inputs together (their varying positions, or a mapped list of inputs) cover the
    -- gradients, and claim something at each member of a family among the attributes.
    for sample in samples do
      if sample.ruleless then continue
      if sample.surrogate then
        surrogates := surrogates + sample.gradients.size
        continue
      let values := sample.gradients.map routePosition
      let joint := candidates.filter fun (certificate, _, varying) =>
        sample.matching.contains certificate && (varying.isEmpty || values.all varying.contains)
      for (member, claiming) in sample.members do
        unless joint.any (claiming.contains ·.1) do
          problems := problems.push s!"{operator}: no derivative certificate claims anything at \
            {member}"
      for route in sample.gradients do
        positions := positions + 1
        let speaking := joint.filter fun (_, fields, inputs) => speaksAbout fields inputs route
        let label := { route with fixed := sample.fixed, choice := sample.label }.render
        if speaking.isEmpty then
          problems := problems.push s!"{operator}: its gradient {label} has no derivative \
            certificate of the canonical form in all its value inputs together that leaves its \
            arguments distinct variables"
        else if !sample.members.isEmpty && sample.members.all fun (_, claiming) =>
            !speaking.any (claiming.contains ·.1) then
          problems := problems.push s!"{operator}: the derivative certificates of its gradient \
            {label} claim nothing at any member of a family among its attributes"
  unless problems.isEmpty do
    throwError m!"the coverage check:\n{"\n".intercalate problems.toList}"
  let count (status : TorchLean.Roundoff.CoverageStatus) : Nat :=
    (configured.filter (·.status == status)).size
  logInfo m!"{specifications.size} operator specifications and {recorders.size} tape \
    constructors are registered with #roundoff_coverage. The {table.ctors.length} constructors \
    of the operator table have the equation lemmas and routes they need, and their {certified} \
    certificates speak about routes. {canonical} derivative certificates have the canonical \
    form, {unconditional} of them without domain premises, and each of the {positions} gradients \
    of their value inputs has one in all the value inputs together that leaves the operator's \
    arguments distinct variables and claims something at a member of each family among its \
    attributes, while the {surrogates} gradients of a surrogate backward need none. The \
    {aliases} alias rules have prepared certificates. Of the {configured.size} analyses for the \
    configured scalar, {count .proved} are proved, {count .conditional} conditional, \
    {count .unsupported} unsupported and {count .failed} failed. \
    {ranged.size - unenclosed.size} of the {ranged.size} operators whose range transfer derives a \
    node's range have an enclosure certificate, and these have none: \
    {", ".intercalate (unenclosed.toList.map (·.getString!))}."

end CoverageCheck

#lint only checkType deprecatedNoSince docBlame impossibleInstance nonClassInstance
  simpComm simpNF synTaut unusedArguments unusedHavesSuffices in TorchLean

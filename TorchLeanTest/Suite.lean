/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.DeepDives.Floats.RoundingBugs
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Runtime
public import TorchLean.NN.Session.Lifecycle
public import TorchLeanTest.Data.NPY
public import TorchLeanTest.Data.Readers
public import TorchLeanTest.Data.Text
public import TorchLeanTest.IR.Pointwise
public import TorchLeanTest.IR.Matmul
public import TorchLeanTest.IR.MoEImport
public import TorchLeanTest.IR.TupleImport
public import TorchLeanTest.IR.PrimitiveImport
public import TorchLeanTest.IR.Export
public import TorchLeanTest.Verification.BuilderImport
public import TorchLeanTest.Verification.CameraCertificates
public import TorchLeanTest.Verification.CertificateParsing
public import TorchLeanTest.Verification.AbCROWNExport
public import TorchLeanTest.Verification.Bundled
public import TorchLeanTest.Verification.HostBounds
public import TorchLeanTest.Verification.BlockRounding
public import TorchLeanTest.Floats.NativePrimitives
public import TorchLeanTest.Floats.Float32Semantics
public import TorchLeanTest.CUDA.MoE
public import TorchLeanTest.CUDA.ParameterAliases
public import TorchLeanTest.CUDA.Scheduler
public import TorchLeanTest.CUDA.KernelGradient
public import TorchLeanTest.CUDA.DeviceInfo
public import TorchLeanTest.CUDA.Selections
public import TorchLeanTest.CUDA.IndexData
public import TorchLeanTest.CUDA.TapeData
public import TorchLeanTest.Interop.Suite
public import TorchLeanTest.CUDA.Suite
public import TorchLeanTest.Tensor.Elementwise
public import TorchLeanTest.Tensor.EinopsLexer
public import TorchLeanTest.Tensor.Elementary
public import TorchLeanTest.Tensor.Operations
public import TorchLeanTest.Tensor.Storage
public import TorchLeanTest.RL.PolicyKL
public import TorchLeanTest.RL.CartPole
public import TorchLeanTest.RL.DQN
public import TorchLeanTest.RL.Losses
public import TorchLeanTest.RL.OffPolicy
public import TorchLeanTest.CLI.Recipe
public import TorchLeanTest.Init.Seed
public import TorchLeanTest.Profiler
public import TorchLeanTest.Profiler.Trainer
public import TorchLeanTest.Profiler.Work
public import TorchLeanTest.Models.LinearRegression
public import TorchLeanTest.Models.LogisticRegression
public import TorchLeanTest.Models.SVM
public import TorchLeanTest.Models.KNN
public import TorchLeanTest.Models.NaiveBayes
public import TorchLeanTest.Models.Trees
public import TorchLeanTest.Models.PCA
public import TorchLeanTest.Models.GMM
public import TorchLeanTest.Models.HMM
public import TorchLeanTest.Models.Hopfield
public import TorchLeanTest.Models.Classifier
public import TorchLeanTest.Models.Layers
public import TorchLeanTest.Models.Minibatch
public import TorchLeanTest.Models.KMeans
public import TorchLeanTest.Models.VAE
public import TorchLeanTest.Models.Diffusion
public import TorchLeanTest.Models.Flow
public import TorchLeanTest.Models.VQVAE
public import TorchLeanTest.Models.GAN
public import TorchLeanTest.Models.GCN
public import TorchLeanTest.Models.MAE
public import TorchLeanTest.Models.CausalTransformer
public import TorchLeanTest.Models.Mamba
public import TorchLeanTest.Models.Tokens
public import TorchLeanTest.Models.T5
public import TorchLeanTest.Models.Decode
public import TorchLeanTest.Models.EncoderDecoder
public import TorchLeanTest.Models.Learning
public import TorchLeanTest.Models.InputDerivatives
public import TorchLeanTest.Examples.Suite
public import TorchLeanExamples.Tree.Hylos
public import TorchLeanExamples.Tree.Unfolds
public import TorchLean.CUDA.Kernel.Table
import TorchLeanTest.Interop.PyTorchEmit
import TorchLeanTest.OpTable
import TorchLeanTest.Tape.BufferPlan
import TorchLeanTest.Tensor.FMA
import TorchLeanTest.Tensor.Frexp
import TorchLeanTest.Tensor.RandomGamma
import TorchLeanTest.Tensor.ReduceOrder
import TorchLeanTest.Verification.FloatTwin
import TorchLeanTest.Verification.OpCert
import TorchLeanTest.Verification.Recorder
import TorchLeanTest.Verification.RoundoffMeaning
import TorchLeanTest.Verification.RoundoffDiscrete
import TorchLeanTest.Verification.RoundoffMatcher
import TorchLeanTest.Verification.RoundoffMatcherTwin
import TorchLeanTest.Verification.RoundoffReuse

/-!
# Suite

`run` calls the checks of TorchLean's executable code against references outside Lean's proofs:
recorded PyTorch outputs and captures, ONNX, files in the NPY, CSV, PPM and certificate formats,
results of CPython, numpy, scikit-learn and Hugging Face `transformers`, the C kernels in `csrc/`,
LibTorch on CUDA and the host's floating point. It also runs one short training of each model
family, the bundled certificate checks of the built `verify` executable, the global seed stream
under concurrent draws, the profiler's recorder on generated recordings and the profiler's
automatic spans on a short CPU training. When LibTorch is linked it runs the CUDA checks too.
With `TORCHLEAN_RGEMM_PROBE` set it makes one rejected call of the reproducible product instead,
with `TORCHLEAN_DEVICE_PROBE` one rejected operation on buffers of two devices, and with
`TORCHLEAN_GRAPH_PROBE` one rejected host computation on configured buffers of incompatible storage
or one rejected pooling.

`checks` lists those checks for `Harness.runChecks`, which runs them on `TORCHLEAN_TEST_JOBS`
threads (by default the hardware threads, at most 8): the CUDA checks one at a time on the main
thread and the host checks on the others.

It also imports the test modules that check at elaboration time, with `#guard` and `example`,
so that building it runs their checks. Its imports are the one list of the test modules:
`scripts/checks/Library.lean` reaches them through it.
-/

@[expose] public section

open Std

namespace TorchLeanTest.Suite
open TorchLean
open TorchLeanTest.Verification
open TorchLeanTest.Tensor
open TorchLeanTest.IR
open TorchLeanTest.Data
open TorchLeanTest.RL
open TorchLeanTest.Harness (Check timed)

/-- Help text of the `nn_tests_suite` executable. -/
def usage : String :=
  String.intercalate "\n"
    [ "TorchLean test suite"
    , ""
    , "Usage:"
    , "  scripts/lake.sh build nn_tests_suite && scripts/lake.sh exe nn_tests_suite"
    , "  scripts/lake.sh exe nn_tests_suite examples   # only the example models"
    , "  scripts/lake.sh exe nn_tests_suite examples vision sequence   # only those families"
    , "  scripts/lake.sh exe nn_tests_suite checks   # only runRegistered and the session checks"
    , ""
    , "Notes:"
    , "  The suite runs the bundled certificate checks of the built verify executable"
    , "  (scripts/lake.sh exe verify -- all); TORCHLEAN_VERIFY overrides its path."
    , "    scripts/lake.sh exe verify -- list   # list all verifier tools"
    , "  TORCHLEAN_TEST_JOBS=<n> runs the checks on n threads (by default the hardware threads,"
    , "  at most 8), the CUDA checks on one of them."
    ]

/-- The host checks of the bundled certificates of the built `verify`, the α,β-CROWN exporter at the
leaf checker, native binary32 parity, and MoE and the parameter-alias snapshots on the host. `run`
calls them, and `nn_tests_suite checks` runs them alone, with the session-reference checks on the
host and, when a CUDA device is usable, on CUDA (`run` reaches those through `Interop.Suite`). -/
def runRegistered : IO Unit := do
  Bundled.run
  AbCROWNExport.run
  TorchLeanTest.Floats.NativePrimitives.run
  IO.println "  native binary32 parity: curated cases match configured binary32"
  TorchLeanTest.CUDA.MoE.run .cpu
  CUDA.ParameterAliases.runCPU

/-- The checks that draw from the global seed stream (`Random.manualSeed`): the stream under
concurrent draws and the CartPole and DQN trainings, in one check so that they do not
run at once. Its CUDA check trains CartPole on CUDA, which `runChecks` starts after the host
part. -/
def seededRL : Check :=
  { name := "RL seeded trainings"
    run := do
      timed "Init.Seed.run" TorchLeanTest.Init.Seed.run
      timed "RL.CartPole.run .cpu" (TorchLeanTest.RL.CartPole.run .cpu)
      timed "RL.DQN.run" TorchLeanTest.RL.DQN.run
      pure [TorchLeanTest.RL.CartPole.run .cuda] }

/-- The check `name` that runs `run .cpu` and gives `run .cuda` as its CUDA check. -/
def onBoth (name : String) (run : Backend.Device → IO Unit) : Check :=
  { name, run := do run .cpu; pure [run .cuda] }

/-- The checks of the suite, for `Harness.runChecks`: the CUDA checks of no host check first, so
the device works while the host checks start, `CUDA.Suite.run` among them (it restores the
process-wide LibTorch settings it changes, and the host checks use none of them); then the host
checks, the longest first, so that no long one starts last. -/
def checks : List Check :=
  [ .onCUDA "CUDA.Suite.run" CUDA.Suite.run
  , .onCUDA "CUDA.MoE.run .cuda" (TorchLeanTest.CUDA.MoE.run .cuda)
  , .onCUDA "CUDA.Scheduler.run .cuda" (CUDA.Scheduler.run .cuda)
  , .onCUDA "Models.Decode.run .cuda" (TorchLeanTest.Models.Decode.run .cuda)
  , .onCUDA "Models.EncoderDecoder.run .cuda" (TorchLeanTest.Models.EncoderDecoder.run .cuda)
  , .onCUDA "CUDA.IndexData.run .cuda" (CUDA.IndexData.run .cuda)
  , .onCUDA "CUDA.DeviceData.runNoTarget .cuda" (CUDA.DeviceData.runNoTarget .cuda)
  , .onCUDA "Models.Minibatch.run .cuda" (TorchLeanTest.Models.Minibatch.run .cuda)
  , .onCUDA "Models.InputDerivatives.run .cuda"
      (TorchLeanTest.Models.InputDerivatives.run .cuda) ] ++
  TorchLeanTest.Models.Learning.checks .cuda ++
  [ seededRL
  , .host "Models.Hopfield.run" TorchLeanTest.Models.Hopfield.run
  , .host "IR.Export.run" IR.Export.run
  , { name := "Interop.Suite.run", run := Interop.Suite.run }
  , .host "Elementwise.run" Elementwise.run ] ++
  TorchLeanTest.Examples.Suite.families.flatMap TorchLeanTest.Examples.Suite.named ++
  TorchLeanTest.Models.Learning.checks .cpu ++
  [ { name := "Models.T5.run", run := TorchLeanTest.Models.T5.run }
  , { name := "Models.Mamba.run", run := TorchLeanTest.Models.Mamba.run }
  , { name := "Models.Tokens.run", run := TorchLeanTest.Models.Tokens.run }
  , { name := "CUDA.KernelGradient.run", run := CUDA.KernelGradient.run }
  , { name := "CUDA.DeviceInfo.run", run := do
      CUDA.DeviceInfo.runHost; pure [CUDA.DeviceInfo.runDevices] }
  , onBoth "CUDA.Selections.run" CUDA.Selections.run
  , .host "CUDA.TapeData.run .cpu" (CUDA.TapeData.run .cpu)
  , onBoth "Verification.BlockRounding.run" TorchLeanTest.Verification.BlockRounding.run
  , .host "MoEImport.run" MoEImport.run
  , .host "TupleImport.run" TupleImport.run
  , .host "PrimitiveImport.run" PrimitiveImport.run
  , .host "IR.Pointwise.run" IR.Pointwise.run
  , .host "IR.Matmul.run" IR.Matmul.run
  , .host "Models.LinearRegression.run" TorchLeanTest.Models.LinearRegression.run
  , .host "Models.LogisticRegression.run" TorchLeanTest.Models.LogisticRegression.run
  , .host "Models.SVM.run" TorchLeanTest.Models.SVM.run
  , .host "Models.KNN.run" TorchLeanTest.Models.KNN.run
  , .host "Models.NaiveBayes.run" TorchLeanTest.Models.NaiveBayes.run
  , .host "Models.Trees.run" TorchLeanTest.Models.Trees.run
  , .host "Models.PCA.run" TorchLeanTest.Models.PCA.run
  , .host "Models.GMM.run" TorchLeanTest.Models.GMM.run
  , .host "Models.HMM.run" TorchLeanTest.Models.HMM.run
  , .host "Models.Classifier.run" TorchLeanTest.Models.Classifier.run
  , .host "Models.Layers.run" TorchLeanTest.Models.Layers.run
  , .host "Models.KMeans.run" TorchLeanTest.Models.KMeans.run
  , .host "Models.VAE.run" TorchLeanTest.Models.VAE.run
  , .host "Models.Diffusion.run" TorchLeanTest.Models.Diffusion.run
  , .host "Models.Flow.run" TorchLeanTest.Models.Flow.run
  , .host "Models.MAE.run" TorchLeanTest.Models.MAE.run
  , TorchLeanTest.Models.GAN.check
  , .host "Models.GCN.run" TorchLeanTest.Models.GCN.run
  , .host "Models.VQVAE.run" TorchLeanTest.Models.VQVAE.run
  , .host "Models.CausalTransformer.run" TorchLeanTest.Models.CausalTransformer.run
  , .host "Floats.Float32Semantics.run" TorchLeanTest.Floats.Float32Semantics.run
  , .host "PolicyKL.run" PolicyKL.run
  , onBoth "RL.Losses.run" TorchLeanTest.RL.Losses.run
  , .host "RL.OffPolicy.run" TorchLeanTest.RL.OffPolicy.run
  , .host "CLI.Recipe.run" TorchLeanTest.CLI.Recipe.run
  , .host "runRegistered" runRegistered
  , .host "NPY.run" NPY.run
  , .host "Readers.run" Readers.run
  , .host "Text.run" Text.run
  , .host "BuilderImport.run" BuilderImport.run
  , .host "CameraCertificates.run" CameraCertificates.run
  , .host "CertificateParsing.run" CertificateParsing.run
  , .host "HostBounds.run" HostBounds.run
  , .host "EinopsLexer.run" EinopsLexer.run
  , .host "Elementary.run" Elementary.run
  , .host "Tensor.Operations.run" TorchLeanTest.Tensor.Operations.run
  , .host "RoundingBugs.SoftmaxCrossEntropy.run"
      TorchLeanExamples.DeepDives.Floats.RoundingBugs.SoftmaxCrossEntropy.run
  , .host "Tensor.Storage.run" Tensor.Storage.run
  , .host "Profiler.run" TorchLeanTest.Profiler.run
  , .host "Profiler.Trainer.run" TorchLeanTest.Profiler.Trainer.run
  , .host "Profiler.Work.run" TorchLeanTest.Profiler.Work.run ]

open TorchLeanExamples.Tree in
/-- The checks of a build without LibTorch. In the backend that `unavailable.c` generates from
`abi.h`, every query returns zero, every setting reads as off, and IO actions are rejected, among
them opening a CUDA session, uploading a tree arena and running a table kernel on an empty input;
`Tree.Hylo.run` and `Tree.Unfold.run` return the host results. -/
def runUnlinked : IO Unit := do
  unless (← LibTorch.version) == "unavailable" && (← LibTorch.deviceCount) == 0 &&
      (← LibTorch.getDeviceCapability 0) == (0, 0) && (← LibTorch.Replay.launches) == 0 &&
      (← LibTorch.getDeterministic) == false do
    throw <| IO.userError "a build without LibTorch read a device, a counter or a setting"
  Harness.refuses "synchronize without LibTorch" "built without LibTorch" LibTorch.synchronize
  Harness.refuses "a buffer without LibTorch" "built without LibTorch" (LibTorch.Buffer.zerosIO 4)
  Harness.refuses "a CUDA session without LibTorch" "built without LibTorch"
    (TorchLean.Session.create (α := Float)
      ({ backend := .maintained .cuda } : TorchLean.Session.Config))
  let leaf : Tree.Arena Float :=
    Tree.Arena.encode (σ := Types.BTree.sig) (T := fun _ => Types.BTree Float) (s := 0) .leaf
  Harness.refuses "a tree upload without LibTorch" "built without LibTorch"
    (Tree.Arena.upload Types.BTree.sig leaf)
  let some table := (Kernel.Table.make
      (Kernel.Scalar.arithmetic (α := FloatLib.Floats.ExecFloat.Binary 5 2)) id :)
    | throw <| IO.userError "the table of the identity in 8 bits: Table.make found no table"
  Harness.refuses "a table over no words without LibTorch" "built without LibTorch"
    (table.runDevice #[])
  let fib ← (Hylos.fibHylo (0.0 : Float) 1.0).run 64 ⟨#[0], #[#[5]], #[]⟩ #[]
  unless match fib with | #[.ok y] => y == 5 | _ => false do
    throw <| IO.userError "Tree.Hylo.run without LibTorch: fib 5 is not 5"
  let tree ← (Unfolds.ofRangeUnfold (α := Float)).run 64 ⟨#[0], #[#[0], #[1]], #[]⟩ #[#[2.5]]
  unless match tree with | #[.ok ⟨_, .node .leaf x .leaf⟩] => x == 2.5 | _ => false do
    throw <| IO.userError "Tree.Unfold.run without LibTorch: the range [0, 1) is not one node"

/-- Run the curated tests, or the one probe the environment selects (`CUDA.Suite.isProbe`), with
the CUDA checks when `cuda` (`Harness.Runtime.cudaChecks`). -/
def run (cuda : Bool) : IO Unit := do
  if ← CUDA.Suite.isProbe then return
  IO.println "== TorchLean: curated tests =="
  Harness.runChecks cuda checks
  unless cuda do
    -- `cudaChecks` gives `false` only for a build without LibTorch.
    runUnlinked
    IO.println "  CUDA kernels: skipped (LibTorch not linked)"
  IO.println "== TorchLean: all curated tests passed =="

/-- The checks of the example families `names`, or of every family when there are none, alone: on
the host, and on CUDA when `cuda`. -/
def runExamples (cuda : Bool) (names : List String) : IO Unit := do
  Harness.runChecks cuda (← TorchLeanTest.Examples.Suite.select names)

/-- Run the suite without arguments, the checks of the example models for `examples` followed by
family names, `runRegistered` and the session-reference checks for `checks`, print `usage` for
`--help` or `-h`, and fail on any other arguments. Each selector first settles whether the CUDA
checks run (`Harness.Runtime.cudaChecks`), so `TORCHLEAN_REQUIRE_CUDA=1` and a CUDA build without a
usable device fail every one of them alike. -/
def main (args : List String) : IO Unit := do
  match args with
  | [] => run (← Harness.Runtime.cudaChecks)
  | "examples" :: names => runExamples (← Harness.Runtime.cudaChecks) names
  | ["checks"] =>
      let cuda ← Harness.Runtime.cudaChecks
      runRegistered
      let onCUDA ← CUDA.SessionRefIdentity.run
      if cuda then onCUDA.forM id
  | ["--help"] | ["-h"] => IO.println TorchLeanTest.Suite.usage
  | _ =>
      IO.eprintln s!"Unknown args: {args}"
      IO.eprintln ""
      IO.eprintln TorchLeanTest.Suite.usage
      throw <| IO.userError "bad CLI args"

end TorchLeanTest.Suite

/-- The `nn_tests_suite` executable: `TorchLeanTest.Suite.main`. -/
def main (args : List String) : IO Unit :=
  TorchLeanTest.Suite.main args

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.CUDA.ParameterAliases
public import TorchLeanTest.CUDA.Numerics
public import TorchLeanTest.CUDA.Softmax
public import TorchLeanTest.CUDA.Elementwise
public import TorchLeanTest.CUDA.Attention
public import TorchLeanTest.CUDA.SelectiveScan
public import TorchLeanTest.CUDA.FFT
public import TorchLeanTest.CUDA.Stress
public import TorchLeanTest.CUDA.ReduceTree
public import TorchLeanTest.CUDA.Indexing
public import TorchLeanTest.CUDA.Graph
public import TorchLeanTest.Models.GraphLayers
public import TorchLeanTest.CUDA.PoolForms
public import TorchLeanTest.CUDA.Extrema
public import TorchLeanTest.CUDA.Upsample
public import TorchLeanTest.CUDA.Layout
public import TorchLeanTest.CUDA.Normalization
public import TorchLeanTest.CUDA.Trainer
public import TorchLeanTest.CUDA.Batch
public import TorchLeanTest.CUDA.Initialization
public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.CUDA.StepState
public import TorchLeanTest.CUDA.Matmul
public import TorchLeanTest.CUDA.MX
public import TorchLeanTest.CUDA.ConvWindows
public import TorchLeanTest.CUDA.Replay
public import TorchLeanTest.CUDA.DeviceData
public import TorchLeanTest.CUDA.Devices
public import TorchLeanTest.CUDA.DeviceOptimizers
public import TorchLeanTest.CUDA.LinalgLoad
public import TorchLeanTest.CUDA.BatchStep
public import TorchLeanTest.CUDA.BufferSink
public import TorchLeanTest.CUDA.BufferRead
public import TorchLeanTest.CUDA.HostOptimizer
public import TorchLeanTest.CUDA.EntrywiseOptimizer
public import TorchLeanTest.CUDA.Auxiliary
public import TorchLeanTest.CUDA.Operators
public import TorchLeanTest.CUDA.Providers
public import TorchLeanTest.CUDA.Sweep
public import TorchLeanTest.CUDA.LinearRegression
public import TorchLeanTest.CUDA.LogisticRegression
public import TorchLeanTest.CUDA.SVM
public import TorchLeanTest.CUDA.PCA
public import TorchLeanTest.CUDA.GMM
public import TorchLeanTest.CUDA.Classifier
public import TorchLeanTest.CUDA.Generated
public import TorchLeanTest.CUDA.Profiler
public import TorchLeanTest.CUDA.Frozen
public import TorchLeanTest.CUDA.DataOnly
public import TorchLeanTest.CUDA.TapeData
public import TorchLeanTest.Interop.LBFGS

/-!
# Suite

One entry point runs the LibTorch CUDA runtime checks of numerical primitives, tape wiring, buffer
ownership, shape validation and training. They compare CUDA results with CPU execution and with
reference values, so the SDK's kernels are tested on the exercised cases only.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA.Suite
open TorchLeanTest.Harness (timed)

/-- The CUDA checks by the names their times are printed under: those of `ParameterAliases`, then
those of each CUDA module imported above. `TorchLeanTest/GPU/Main.lean` runs each one alone. -/
def parts : List (String × IO Unit) :=
  [ ("CUDA.ParameterAliases.runCUDA", CUDA.ParameterAliases.runCUDA)
  , ("Numerics.run", Numerics.run)
  , ("Softmax.run", Softmax.run)
  , ("Elementwise.run", Elementwise.run)
  , ("Attention.run", Attention.run)
  , ("Batch.run", Batch.run)
  , ("SelectiveScan.run", SelectiveScan.run)
  , ("FFT.run", FFT.run)
  , ("Stress.run", Stress.run)
  , ("ReduceTree.run", ReduceTree.run)
  , ("Indexing.run", Indexing.run)
  , ("Graph.run", Graph.run)
  , ("GraphLayers.runCUDA", Models.GraphLayers.runCUDA)
  , ("PoolForms.run", PoolForms.run)
  , ("Extrema.run", Extrema.run)
  , ("Normalization.run", Normalization.run)
  , ("Upsample.run", Upsample.run)
  , ("Layout.run", Layout.run)
  , ("Trainer.run", Trainer.run)
  , ("Initialization.run", Initialization.run)
  , ("Matmul.run", Matmul.run)
  , ("MX.run", MX.run)
  , ("ConvWindows.run", ConvWindows.run)
  , ("Steps.run", Steps.run)
  , ("StepState.run", StepState.run)
  , ("Replay.run", Replay.run)
  , ("DeviceData.run", DeviceData.run)
  , ("Devices.run", Devices.run)
  , ("DeviceOptimizers.run", DeviceOptimizers.run)
  , ("LinalgLoad.run", LinalgLoad.run)
  , ("BatchStep.run", BatchStep.run)
  , ("BufferSink.run", BufferSink.run)
  , ("BufferRead.run", BufferRead.run)
  , ("HostOptimizer.run", HostOptimizer.run)
  , ("EntrywiseOptimizer.run", EntrywiseOptimizer.run)
  , ("Interop.LBFGS.runCUDA", Interop.LBFGS.runCUDA)
  , ("Auxiliary.run", Auxiliary.run)
  , ("Operators.run", Operators.run)
  , ("Providers.run", Providers.run)
  , ("Sweep.run", Sweep.run)
  , ("CUDA.LinearRegression.run", CUDA.LinearRegression.run)
  , ("CUDA.LogisticRegression.run", CUDA.LogisticRegression.run)
  , ("CUDA.SVM.run", CUDA.SVM.run)
  , ("CUDA.PCA.run", CUDA.PCA.run)
  , ("CUDA.GMM.run", CUDA.GMM.run)
  , ("CUDA.Classifier.run", CUDA.Classifier.run)
  , ("Generated.run", Generated.run)
  , ("CUDA.Profiler.run", CUDA.Profiler.run)
  , ("Frozen.run", Frozen.run)
  , ("DataOnly.run", DataOnly.run)
  , ("TapeData.run", TapeData.run .cuda) ]

/-- Runs `parts` in order, with the first replay of every capture checked against its calls run
one by one (`LibTorch.Replay.setCheck`). The check is process-wide, so `run` turns it back to its
initial value, on exactly when `TORCHLEAN_REPLAY_CHECK` is `1`, for the CUDA checks the suite runs
after these. `TorchLeanTest/Suite.lean` calls it when LibTorch is linked and a CUDA device is
visible. -/
def run : IO Unit := do
  LibTorch.Replay.setCheck true
  try
    IO.println "=== Runtime CUDA checks ==="
    for (name, check) in parts do
      timed name check
    IO.println "=== CUDA checks completed ==="
  finally
    LibTorch.Replay.setCheck ((← IO.getEnv "TORCHLEAN_REPLAY_CHECK") == some "1")

/-- Make the one rejected call selected by `TORCHLEAN_RGEMM_PROBE`, `TORCHLEAN_DEVICE_PROBE` or
`TORCHLEAN_GRAPH_PROBE`, checked in that order, and return whether one was set. A rejected
call ends its process, so the checks of the reproducible product, of two devices and of the graph
executor start each rejection as a new process of the executable that runs them, with the variable
set and no arguments (`Harness.Process.checkRefusals`). Both executables dispatch here on that
path: `nn_tests_suite` in its run without arguments (`Suite.run`), after settling whether the CUDA
checks run, and `gpu_checks` before it reads its arguments. -/
def isProbe : IO Bool := do
  for (key, probe) in [("TORCHLEAN_RGEMM_PROBE", Matmul.probe),
      ("TORCHLEAN_DEVICE_PROBE", Devices.probe), ("TORCHLEAN_GRAPH_PROBE", Graph.probe)] do
    if let some name ← IO.getEnv key then
      probe name
      return true
  return false

end CUDA.Suite
end TorchLeanTest

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Verification.CertificatePreconditions
public import TorchLeanTest.Floats.DirectedConversion
public import TorchLeanTest.Interop.IRPyTorch
public import TorchLeanTest.Interop.LBFGS
public import TorchLeanTest.Interop.Recipe
public import TorchLeanTest.Interop.StepLog
public import TorchLeanTest.Interop.PyTorchRoundtrip
public import TorchLeanTest.Interop.RL
public import TorchLeanTest.CUDA.SessionRefIdentity
public import TorchLeanTest.Interop.ONNX
public import TorchLeanTest.Interop.Safetensors
public import TorchLeanTest.Floats.HalfPrecision

/-!
# Float runtime suite

`run` calls the float runtime checks against outside references: the readers of certificate JSON,
the native binary32 conversion, the modules `PyTorch.emit` writes run in PyTorch, binary16 and
bfloat16 against FloatLib, the PyTorch state dicts against PyTorch's recorded outputs, the JSON
naturals of artifacts, certificates and rollouts, session references, L-BFGS against
`torch.optim.LBFGS`, coupled weight decay, the multi-step and warm-up cosine schedules and label
smoothing against PyTorch, the per-update log against CPython's JSON reader, the ONNX bridge, and
safetensors files and Hugging Face models against
PyTorch, JAX and transformers. They run on the
host, and `run` gives the session-reference checks that `CUDA.SessionRefIdentity.run` gives
as its CUDA checks: those on CUDA, and with LibTorch the host one as well.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
open TorchLeanTest.Verification
open TorchLeanTest.Floats
namespace Interop.Suite
open TorchLeanTest.Harness (timed)

/-- Run the float runtime checks on the host and give the session-reference checks of
`CUDA.SessionRefIdentity.run`. -/
def run : IO (List (IO Unit)) := do
  timed "CertificatePreconditions.run" CertificatePreconditions.run
  timed "Floats.DirectedConversion.run" Floats.DirectedConversion.run
  timed "IRPyTorch.run" IRPyTorch.run
  timed "HalfPrecision.run" HalfPrecision.run
  timed "PyTorchRoundtrip.run" PyTorchRoundtrip.run
  timed "RL.run" RL.run
  let onCUDA ← timed "CUDA.SessionRefIdentity.run" CUDA.SessionRefIdentity.run
  timed "LBFGS.run" LBFGS.run
  timed "Recipe.run" Recipe.run
  timed "StepLog.run" StepLog.run
  timed "ONNX.run" ONNX.run
  timed "Safetensors.run" Safetensors.run
  pure onCUDA

end Interop.Suite
end TorchLeanTest

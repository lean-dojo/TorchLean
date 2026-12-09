/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Admission
public import TorchLean.CUDA.LibTorch.Controls

/-!
# Admission of the linked LibTorch backend

The native capsules that `Backend.Admission` excludes on the backend this process links. The
backend is identified by its GPU runtime and release and by its torch release, as the LibTorch
bridge reports them (`LibTorch.platform`, `LibTorch.version`), and `Backend.Admission.refusals`
returns the capsules that the recorded runs of the GPU checks reject there. A CUDA session adds
them to its configured refusals when it opens (`Session.create`).
-/

public section

namespace TorchLean
namespace Backend
namespace Admission

/-- Whether `current` has warned that its backend has no run of its own. -/
private initialize unrecordedWarned : IO.Ref Bool ← IO.mkRef false

/-- The refusals of the linked backend (`LibTorch.platform` with `LibTorch.version`). When no run
is recorded for this exact backend, the refusals are those of every recorded run of the same GPU
runtime, and the first call warns on standard error that any other capsule selected here runs
without a recorded pass of the checks. -/
def current : IO (Array Backend.Refusal) := do
  let platform ← LibTorch.platform
  let torch ← LibTorch.version
  if (run? platform torch).isNone then
    unless ← unrecordedWarned.swap true do
      IO.eprintln s!"torch: {platform} with torch {torch} has no checked run in \
        `Backend.Admission.runs`, so the capsules that runs of {runtime platform} refuse are \
        refused, and a selected capsule they do not refuse runs without a recorded pass; run the \
        checks of `gpu_checks list` on it and record the run"
  pure (refusals platform torch)

end Admission
end Backend
end TorchLean

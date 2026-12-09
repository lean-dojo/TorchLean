/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Availability

/-!
# Admission of native providers

Before a native provider's capsule, such as an entry of `LibTorch.OpKernel.ofOp`, is used on a GPU
backend, we run the GPU checks of `gpu_checks list` on that backend and record the result here. A
capsule that failed a check on a backend is rejected there, and selection does not use a rejected
capsule (`Availability.admitsCapsule`, which also requires its device and provider). A backend is
identified by the GPU runtime the bridge is built against, with its release (`LibTorch.platform`,
such as `HIP 7.2`), and by the torch release (`LibTorch.version`). `runs` holds one recorded run
per backend: the device, the date, how many of the checks passed (subnormals included), and each
rejected capsule with the check that failed and its result.

A CUDA session on a recorded backend excludes that run's rejected capsules
(`Availability.refused`), so their operators run on TorchLean's generated entries
(`LibTorch.OpKernel.generated`) or fail to select, and the error message names the rejection. A
run lists only the capsules it rejects, not those that passed, so every other capsule stays
admitted, including one added after the run. A session on a backend with no run of its own
excludes every capsule that a run of the same runtime rejects and warns that the backend has no
run. It admits every other capsule, so a capsule selected there runs without a recorded pass on
this backend: neither the warning nor the inherited rejections mean that a capsule passes there.
Where the runs of its runtime reject nothing, no capsule is excluded. A new backend, torch release
or native entry is checked the same way: run the checks of `gpu_checks list` on it
(`scripts/amd/lease.sh` on an AMD node) and record the run here. The backend's identity comes from
the LibTorch bridge, so the rejections for the linked backend (`current`) are read in the LibTorch
adapter, `TorchLean.NN.LibTorch.Admission`, and this module imports no backend.
-/

@[expose] public section

namespace TorchLean
namespace Backend
namespace Admission

/-- A capsule that a run rejects: the `gpu_checks` check that failed and its result. -/
structure Refused where
  /-- The rejected capsule's name. -/
  capsule : String
  /-- The `gpu_checks` check that failed. -/
  check : String
  /-- The check's result. -/
  finding : String
  deriving Repr

/-- A run of the checks of `gpu_checks list` on one backend. -/
structure Run where
  /-- The GPU runtime and release, as `LibTorch.platform` reports them. -/
  platform : String
  /-- The torch release, as `LibTorch.version` reports it. -/
  torch : String
  /-- The device and its software. -/
  device : String
  /-- The day of the run. -/
  date : String
  /-- The checks run and the checks passed. -/
  checks : Nat × Nat
  /-- The capsules rejected by the failed checks. -/
  refused : Array Refused := #[]
  deriving Repr

/-- The recorded runs. -/
def runs : Array Run := #[
  { platform := "CUDA 13.0", torch := "2.13.0", device := "NVIDIA A100-SXM4-80GB",
    date := "2026-11-30", checks := (38, 38) },
  -- The one failed check, `numerics`: ROCm's cross-entropy loses the combined subnormal tail of
  -- the loss. The run rejects no capsule, because rejecting cross-entropy over an error that small
  -- would block too many models; ATen's kernel runs it on ROCm, and the GPU guide documents how
  -- its result can differ from TorchLean's semantics.
  { platform := "HIP 7.2", torch := "2.13.0",
    device := "AMD Instinct MI355X (gfx950), ROCm 7.2.4", date := "2026-11-29",
    checks := (37, 36) }]

/-- The runtime of a platform string, its first word: `CUDA` or `HIP`. -/
def runtime (platform : String) : String :=
  (platform.splitOn " ").headD platform

/-- The rejection `refused` in the form `Availability` records, naming the run. -/
def Run.refusal (run : Run) (refused : Refused) : Backend.Refusal :=
  { capsule := refused.capsule
    reason := s!"check `{refused.check}` of {run.platform} with torch {run.torch} failed on " ++
      s!"{run.device} ({run.date}): {refused.finding}" }

/-- The run of a backend, if one is recorded. -/
def run? (platform torch : String) : Option Run :=
  runs.find? fun run => run.platform == platform && run.torch == torch

/-- The rejections that apply to a session on `platform` with torch `torch`: those of its own run,
or, when it has none, those of every run of the same runtime. Every other capsule stays admitted
and, where selected, runs without a recorded pass on this backend. -/
def refusals (platform torch : String) : Array Backend.Refusal :=
  match run? platform torch with
  | some run => run.refused.map run.refusal
  | none =>
      (runs.filter fun run => runtime run.platform == runtime platform).flatMap fun run =>
        run.refused.map run.refusal

end Admission
end Backend
end TorchLean

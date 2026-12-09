/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Capsule

/-!
# Backend Availability

Build-dependent availability for backend implementations.

`KernelPolicy` says which capsules selection may use, and `Availability` says which devices and
providers a build declares and which capsules the backend's checks rejected. CPU-only and LibTorch
CUDA builds share one semantic registry and expose different implementations to the planner. A
declaration discovers nothing at run time, so executable paths probe the linked runtime before
launching work, and a CUDA session reads its rejected capsules from the admission table
(`TorchLean.Backend.Admission`) for the runtime it finds.
-/

@[expose] public section

namespace TorchLean
namespace Backend

/-- A capsule the backend does not admit, and why: the check that failed, the run and its result.
-/
structure Refusal where
  /-- The rejected capsule's name, such as `libtorch.cross_entropy`. -/
  capsule : String
  /-- The check, the run and its result. -/
  reason : String
  deriving Repr, BEq

/-- Devices and providers declared available to backend planning, and the rejected capsules. -/
structure Availability where
  /-- Devices available to planning. -/
  devices : Array Device := #[.cpu]
  /-- Providers available to planning. -/
  providers : Array Provider := #[.reference, .torchLean]
  /-- Capsules this backend's checks rejected. -/
  refused : Array Refusal := #[]
  deriving Repr

namespace Availability

/-- The rejection of the capsule named `name`, if any. -/
def refusal? (a : Availability) (name : String) : Option Refusal :=
  a.refused.find? (·.capsule == name)

/-- Whether this build declares the capsule's device and provider and its checks did not reject
it. -/
def admitsCapsule (a : Availability) (c : KernelCapsule) : Bool :=
  a.devices.contains c.device && a.providers.contains c.provider && (a.refusal? c.name).isNone

/-- Whether an implementation's provider and device are available on this build. -/
def isAvailable (a : Availability) (impl : Implementation) : Bool :=
  a.devices.contains impl.device && a.providers.contains impl.provider

/-- `impl` without the capsules that `a` rejects. -/
def restrict (a : Availability) (impl : Implementation) : Implementation where
  name := impl.name
  provider := impl.provider
  device := impl.device
  capsule? op := (impl.capsule? op).filter fun c => (a.refusal? c.name).isNone
  capsule_op op c h := impl.capsule_op op c (Option.eq_some_of_filter_eq_some h)
  capsule_provider op c h := impl.capsule_provider op c (Option.eq_some_of_filter_eq_some h)
  capsule_device op c h := impl.capsule_device op c (Option.eq_some_of_filter_eq_some h)

/-- Keep only implementations available on this build, without the rejected capsules. -/
def filter (a : Availability) (impls : Array Implementation) : Array Implementation :=
  (impls.filter a.isAvailable).map a.restrict

/-- The filtered implementations offer `c` for `op` exactly when `impls` does and `a` admits `c`,
because every offered capsule has its implementation's provider and device. -/
theorem offers_filter {a : Availability} {impls : Array Implementation} {ins outs : List Port}
    {op : Op ins outs} {c : KernelCapsule} :
    Implementation.Offers (a.filter impls) op c ↔
      Implementation.Offers impls op c ∧ a.admitsCapsule c = true := by
  constructor
  · rintro ⟨restricted, hrestricted, hc⟩
    obtain ⟨impl, hfiltered, rfl⟩ := Array.mem_map.mp hrestricted
    obtain ⟨hmem, havailable⟩ := Array.mem_filter.mp hfiltered
    obtain ⟨hc, hadmitted⟩ := Option.filter_eq_some_iff.mp hc
    refine ⟨⟨impl, hmem, hc⟩, ?_⟩
    simpa [admitsCapsule, isAvailable, impl.capsule_provider op c hc,
      impl.capsule_device op c hc, hadmitted] using havailable
  · rintro ⟨⟨impl, hmem, hc⟩, havailable⟩
    simp only [admitsCapsule, Bool.and_eq_true] at havailable
    refine ⟨a.restrict impl, Array.mem_map.mpr ⟨impl, Array.mem_filter.mpr ⟨hmem, ?_⟩, rfl⟩,
      Option.filter_eq_some_iff.mpr ⟨hc, havailable.2⟩⟩
    simpa [isAvailable, impl.capsule_provider op c hc,
      impl.capsule_device op c hc] using havailable.1

/-- Availability of a CPU-only build: the CPU device with the reference and TorchLean providers. -/
def cpu : Availability := {}

/-- Availability of a LibTorch CUDA build: `cpu` plus the CUDA device and the LibTorch provider. -/
def cuda : Availability :=
  { devices := #[.cpu, .cuda]
    providers := #[.reference, .torchLean, .libTorch] }

end Availability

end Backend
end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Grouping.Coalescing
public import TorchLean.Verify.NumericalCertificate.Contracts

/-!
# Numerical certificate policy guards

`deriveNodeRange` passes every node whose range transfer requires a reduction policy
(`TransferEntry.reduction`) through `policyGuard` before its transfer, and the guard reads the
numerical policy of the node's kernel in `kernelIndex`. The transfers that require one are those of
the matrix product, the scaled contraction, the sum reduction, the mean, sum and average pooling,
each in the left fold, mean squared error and LayerNorm. `kernelIndex` rejects a plan with two
kernels for one node, so the kernel the guard reads is the plan's only kernel for the node, and it
passes the plan's policy and evidence gate (`deriveNodeRange_kernel`). The theorems are about the
plan, that is, which reduction policy the selected kernel declares. They say nothing about whether
a native implementation of that kernel follows the policy.
-/

@[expose] public section

namespace TorchLean.NumericalCertificate

open Backend
open IR

/-- What `kernelIndex` has built after the kernels `done`: every entry of `index` is a kernel of
`done` at its node id, and every kernel of `done` is the entry at its node id. -/
def KernelIndexed (done : List PlannedNodeKernel) (index : Array (Option PlannedNodeKernel)) :
    Prop :=
  (∀ id kernel, index[id]? = some (some kernel) → kernel ∈ done ∧ kernel.nodeId = id) ∧
    ∀ kernel ∈ done, index[kernel.nodeId]? = some (some kernel)

/-- One successful step of `kernelIndex` records its kernel and keeps the others. -/
theorem KernelIndexed.step {done : List PlannedNodeKernel}
    {index next : Array (Option PlannedNodeKernel)} {kernel : PlannedNodeKernel}
    (hindexed : KernelIndexed done index) (hstep : kernelIndex.step index kernel = .ok next) :
    KernelIndexed (done ++ [kernel]) next := by
  unfold kernelIndex.step at hstep
  split at hstep
  next hfree =>
    cases hstep
    have hlt : kernel.nodeId < index.size := (Array.getElem?_eq_some_iff.mp hfree).1
    obtain ⟨hentries, hdone⟩ := hindexed
    constructor
    · intro id other hother
      rw [Array.set!, Array.getElem?_setIfInBounds] at hother
      by_cases hid : kernel.nodeId = id
      · simp only [hid, ↓reduceIte] at hother
        subst hid
        simp_all
      · simp only [hid, ↓reduceIte] at hother
        obtain ⟨hmem, hother⟩ := hentries id other hother
        exact ⟨List.mem_append_left _ hmem, hother⟩
    · intro other hmem
      rw [Array.set!, Array.getElem?_setIfInBounds]
      rcases List.mem_append.mp hmem with hmem | hmem
      · have hat := hdone other hmem
        by_cases hid : kernel.nodeId = other.nodeId
        · rw [hid, hat] at hfree
          cases hfree
        · simp [hid, hat]
      · simp_all
  all_goals cases hstep

/-- `kernelIndex` folded over `kernels` after `done` has indexed `done ++ kernels`. -/
theorem KernelIndexed.foldlM :
    ∀ {kernels done : List PlannedNodeKernel} {index result : Array (Option PlannedNodeKernel)},
      KernelIndexed done index → kernels.foldlM kernelIndex.step index = .ok result →
        KernelIndexed (done ++ kernels) result
  | [], _, _, _, hindexed, h => by
      cases h
      simpa using hindexed
  | kernel :: rest, done, index, result, hindexed, h => by
      rw [List.foldlM_cons] at h
      cases hstep : kernelIndex.step index kernel with
      | error _ => rw [hstep] at h; cases h
      | ok next =>
          rw [hstep] at h
          simpa using KernelIndexed.foldlM (hindexed.step hstep) h

/-- A kernel the index holds at node `id` is a kernel of the plan for that node, the plan's only
one, and it passes the plan's policy and evidence gate. -/
theorem kernelIndex_unique {plan : AcceptedGraphKernelPlan} {nodeCount : Nat}
    {kernels : Array (Option PlannedNodeKernel)} (hindex : kernelIndex plan nodeCount = .ok kernels)
    {id : Nat} {kernel : PlannedNodeKernel} (hkernel : kernels[id]? = some (some kernel)) :
    kernel ∈ plan.graphPlan.kernels ∧ kernel.nodeId = id ∧
      (∀ other ∈ plan.graphPlan.kernels, other.nodeId = id → other = kernel) ∧
      kernel.toPlannedKernel.isAcceptable plan.policy = true := by
  unfold kernelIndex at hindex
  rw [← Array.foldlM_toList] at hindex
  have hempty : KernelIndexed [] (Array.replicate nodeCount none) := by
    constructor
    · intro id kernel h
      rw [Array.getElem?_replicate] at h
      split at h <;> cases h
    · simp
  obtain ⟨hentries, hdone⟩ := hempty.foldlM hindex
  obtain ⟨hmem, hid⟩ := hentries id kernel hkernel
  have hmem : kernel ∈ plan.graphPlan.kernels := by simpa using hmem
  refine ⟨hmem, hid, ?_, plan.node_isAcceptable kernel hmem⟩
  intro other hother hotherId
  have hat := hdone other (by simpa using hother)
  rw [hotherId, hkernel] at hat
  cases hat
  rfl

/-- The policy guard succeeds exactly when node `id` has a kernel that declares the required
reduction policy. -/
theorem policyGuard_eq_ok_iff {kernels : Array (Option PlannedNodeKernel)} {id : Nat}
    {node : Node} {required : ReductionPolicy} :
    policyGuard kernels id node required = .ok () ↔
      ∃ kernel, kernels[id]? = some (some kernel) ∧
        kernel.capsule.numericalPolicy.reduction = required := by
  unfold policyGuard
  split
  next kernel hkernel =>
    by_cases hreduction : kernel.capsule.numericalPolicy.reduction = required
    · simp [hkernel, hreduction, Pure.pure, Except.pure]
    · simp only [hreduction, ↓reduceIte]
      constructor
      · intro h; cases h
      · rintro ⟨other, hother, hotherReduction⟩
        rw [hkernel] at hother
        cases hother
        exact absurd hotherReduction hreduction
  next hnone =>
    constructor
    · intro h; cases h
    · rintro ⟨kernel, hkernel, _⟩
      exact absurd hkernel (hnone kernel)

open FloatLib.Floats (ExecFloat) in
open FloatLib.Floats.Formats.BinaryInterchange in
/-- A node range derived in any format for a node whose transfer requires the reduction policy
`required` passed the policy guard: the plan has exactly one kernel for the node, it declares
`required`, and it passes the accepted plan's policy and evidence gate. -/
theorem deriveNodeRange_kernel {α : Type} {format : FloatFormat}
    {storage : Configured.StoragePlan format} {code : Type}
    [ConfiguredCarrier α format storage code] [ExecFloat.ModelCodec storage (Model format) code]
    {plan : AcceptedGraphKernelPlan} {nodeCount : Nat}
    {context : RangeContext α} (hindex : kernelIndex plan nodeCount = .ok context.kernels)
    {id : Nat} {node : Node} {entry : TransferEntry} {required : ReductionPolicy}
    {result : RangeTransferResult format storage code} (hentry : rangeTransfer? node = some entry)
    (hrequired : entry.reduction = some required)
    (hderive : deriveNodeRange context id node = .ok result) :
    ∃ kernel ∈ plan.graphPlan.kernels, kernel.nodeId = id ∧
      (∀ other ∈ plan.graphPlan.kernels, other.nodeId = id → other = kernel) ∧
      kernel.capsule.numericalPolicy.reduction = required ∧
      kernel.toPlannedKernel.isAcceptable plan.policy = true := by
  unfold deriveNodeRange at hderive
  simp only [hentry, hrequired] at hderive
  have hguard : policyGuard context.kernels id node required = .ok () := by
    cases hg : policyGuard context.kernels id node required with
    | error _ => rw [hg] at hderive; cases hderive
    | ok _ => rfl
  obtain ⟨kernel, hkernel, hreduction⟩ := policyGuard_eq_ok_iff.mp hguard
  obtain ⟨hmem, hid, hunique, hacceptable⟩ := kernelIndex_unique hindex hkernel
  exact ⟨kernel, hmem, hid, hunique, hreduction, hacceptable⟩

end TorchLean.NumericalCertificate

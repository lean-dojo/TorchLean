/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
import all TorchLean.NN.Session.Backend
import all TorchLean.NN.Session
import TorchLean.NN.LibTorch.Kernel
import TorchLean.NN.Data.Monad
import TorchLean.NN.Tape.Apply.Correctness
import TorchLean.NN.Backend.Planner.Soundness

/-!
# Capsule selection and execution in `Session.apply`

We prove which capsules `TorchLean.Session.selectedCapsule` can return
and which program `Session.apply` and `Session.applyRandom` run with them. `IO.Ref` reads
and writes are opaque, so the statements are equations between `IO` programs and facts about the
values a program can return (`MonadAttach.CanReturn`).

Three theorems tie a reference capsule to `Op.rule?`, the rule `Tape.apply` runs. With the
maintained CPU profile, every capsule the session selects is the capsule of
`TorchLean.Backend.Reference.contract? op` (`Session.selectedCapsule_of_cpu`),
`Session.apply` records `op` with `Session.recordApply` (`Session.apply_of_cpu`), and
`Session.recordApply` runs `Tape.apply` on the CPU tape `t`, stores the tape it returns and
returns its outputs, with `t.size`, the id of the appended node, at a value output
(`Session.recordApply_eq_recordCPU`).
`TorchLean.Tape.apply_node` states that the node at `t.size` is the recorded node of the rule
`op.rule?` returns.

Main declarations:
- `Session.Config.planOp_sound`: a kernel the planner accepts comes from the effective profile.
- `Session.selectedCapsule_sound`: a selected capsule is the accepted kernel's capsule, with
  the operator's wire record and the session's device.
- `Session.selectedCapsule_of_cpu` and `Session.selectedCapsule_of_cuda`: the capsules of the
  maintained profiles.
- `Session.runsOnCUDA_eq_ok_false_iff` and `Session.runsOnCUDA_eq_ok_true_iff`: the two
  kinds of capsule `runsOnCUDA` accepts.
- `Session.recordSelected_of_reference_cpu`, `Session.recordSelected_of_cuda` and
  `Session.recordSelected_of_runsOnCUDA_eq_error`: the program for each kind of capsule.
- `Session.recordApply_eq_recordCPU`: the CPU tape step.
- `Session.apply_of_cpu`, `Session.apply_of_cuda`, `Session.applyRandom_of_cpu` and
  `Session.applyRandom_of_cuda`: the programs of `apply` and `applyRandom` on the maintained
  profiles, `apply`'s for a session without operators of its owner (`Session.operators?`), which
  `apply` asks first and `applyRandom` does not.
-/

public section

namespace TorchLean.Backend.KernelCapsule

/-- `c.validateEagerRequest op device = .ok ()` exactly when `c.op = op` and `c.device = device`. -/
theorem validateEagerRequest_eq_ok_iff {c : KernelCapsule} {op : Op.Wire}
    {device : Device} :
    c.validateEagerRequest op device = .ok () ↔ c.op = op ∧ c.device = device := by
  by_cases hop : c.op = op <;> by_cases hdevice : c.device = device <;>
    simp [validateEagerRequest, hop, hdevice, throw, throwThe, MonadExceptOf.throw, bind,
      Except.bind, pure, Except.pure]

end TorchLean.Backend.KernelCapsule

namespace TorchLean.Session.Config

/-- A kernel `k` with `config.planOp op gradEnabled = .ok k` comes from the effective profile
`config.effectiveBackendProfile gradEnabled`, `profile` here: `k` has the wire record of `op` and
`profile.policy`, and its capsule is offered for `op` by `profile.implementations`, admitted by
`profile.availability` and admissible under `profile.policy`. -/
theorem planOp_sound {config : Config} {ins outs : List Port} {op : Op ins outs}
    {gradEnabled : Bool} {k : Backend.AcceptedKernel} {profile : Backend.Profile}
    (hprofile : config.effectiveBackendProfile gradEnabled = profile)
    (h : config.planOp op gradEnabled = .ok k) :
    k.op = Op.encode ⟨ins, outs, op⟩ ∧ k.policy = profile.policy ∧
      Backend.Implementation.Offers profile.implementations op k.capsule ∧
      profile.availability.admitsCapsule k.capsule = true ∧
      k.capsule.isAdmissible profile.policy = true := by
  unfold planOp at h
  simp only [hprofile, bind, Except.bind] at h
  cases hplan : profile.planOps #[⟨ins, outs, op⟩] with
  | error e => simp [hplan] at h
  | ok plan =>
    simp only [hplan] at h
    cases hk : plan.kernels[0]? with
    | none => simp [hk] at h
    | some kernel =>
      simp only [hk] at h
      cases hacc : kernel.accept profile.policy with
      | error failures => simp [hacc] at h
      | ok accepted =>
        simp only [hacc, Except.ok.injEq] at h
        subst h
        obtain ⟨-, hop, hcapsule, hpolicy⟩ := Backend.PlannedKernel.accept_eq_ok_iff.mp hacc
        obtain ⟨-, hsound⟩ := Backend.Profile.planOps_sound hplan
        obtain ⟨⟨e, he, hkop, hoffers⟩, -, havailable, hadmissible⟩ :=
          hsound kernel (Array.mem_of_getElem? hk)
        have he' : e = ⟨ins, outs, op⟩ := by simpa using he
        subst he'
        rw [hop, hcapsule, hpolicy]
        exact ⟨hkop, rfl, hoffers, havailable, hadmissible⟩

/-- On a maintained profile, the effective profile has the maintained implementation tables. -/
private theorem implementations_of_maintained {config : Config} {gradEnabled : Bool}
    {device : Backend.Device} (hbackend : config.backend = .maintained device) :
    (config.effectiveBackendProfile gradEnabled).implementations = Backend.Registry.maintained := by
  unfold effectiveBackendProfile
  rw [hbackend]
  cases device <;> cases gradEnabled <;> rfl

/-- On a maintained profile, the session's device is the selected one. -/
private theorem device_of_maintained {config : Config} {device : Backend.Device}
    (hbackend : config.backend = .maintained device) : config.device = device := by
  simp [Config.device, hbackend]

end TorchLean.Session.Config

namespace TorchLean.Session

variable {α : Type} [Storage α]

/-- A capsule `c` that `s.selectedCapsule op` can return is the capsule of a kernel `k` with
`s.options.planOp op s.gradEnabled = .ok k`, and `c` names the wire record of `op` and the
session's device. -/
theorem selectedCapsule_sound {s : Session α} {ins outs : List Port} {op : Op ins outs}
    {c : Backend.KernelCapsule} (h : MonadAttach.CanReturn (s.selectedCapsule op) c) :
    ∃ k, s.options.planOp op s.gradEnabled = .ok k ∧ k.capsule = c ∧
      c.op = Op.encode ⟨ins, outs, op⟩ ∧ c.device = s.options.device := by
  unfold selectedCapsule at h
  dsimp only at h
  obtain ⟨selections, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
  -- `c` is the capsule of a selection of the record of `op` at `s.gradEnabled`, kept or planned.
  suffices hc : ∃ e : Selection s.options, e.wire = Op.encode ⟨ins, outs, op⟩ ∧
      e.gradEnabled = s.gradEnabled ∧ e.kernel.capsule = c by
    obtain ⟨e, hwire, hgrad, rfl⟩ := hc
    have hplan := e.planOp_eq_ok op hwire.symm
    have hvalid := e.validateEagerRequest_eq_ok
    rw [hgrad] at hplan
    rw [hwire] at hvalid
    obtain ⟨hop, hdevice⟩ := Backend.KernelCapsule.validateEagerRequest_eq_ok_iff.mp hvalid
    exact ⟨e.kernel, hplan, rfl, hop, hdevice⟩
  split at h
  · rename_i selection _
    exact ⟨selection.1, selection.2.1, selection.2.2,
      LawfulMonadAttach.eq_of_canReturn_pure h⟩
  · split at h
    · obtain ⟨selection, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
      refine ⟨selection.1, selection.2.1, selection.2.2, ?_⟩
      obtain ⟨_, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
      obtain ⟨selected, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
      split at h
      · exact LawfulMonadAttach.eq_of_canReturn_pure h
      · obtain ⟨_, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
        split at h
        · obtain ⟨_, -, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
          exact LawfulMonadAttach.eq_of_canReturn_pure h
        · exact LawfulMonadAttach.eq_of_canReturn_pure h
    · simp only [EIO.throw_bind] at h
      exact absurd h EIO.not_canReturn_throw

/-- On the maintained CPU profile, a capsule `c` that `s.selectedCapsule op` can return is
offered for `op` by `Backend.Reference.implementation`: it is the capsule of
`Backend.Reference.contract? op`, of provider `reference` on device `cpu`. -/
theorem selectedCapsule_of_cpu {s : Session α} {ins outs : List Port} {op : Op ins outs}
    {c : Backend.KernelCapsule} (hbackend : s.options.backend = .maintained .cpu)
    (h : MonadAttach.CanReturn (s.selectedCapsule op) c) :
    Backend.Reference.implementation.capsule? op = some c ∧ c.provider = .reference ∧
      c.device = .cpu ∧
      ∃ contract, Backend.Reference.contract? op = some contract ∧
        c = contract.capsule .reference .cpu op := by
  obtain ⟨k, hplan, rfl, -, hcdevice⟩ := selectedCapsule_sound h
  obtain ⟨-, -, ⟨impl, himpl, hoffer⟩, -, -⟩ := Config.planOp_sound rfl hplan
  rw [Config.implementations_of_maintained hbackend] at himpl
  simp only [Backend.Registry.maintained, List.mem_toArray, List.mem_cons, List.not_mem_nil,
    or_false] at himpl
  rcases himpl with rfl | rfl | rfl
  · rw [LibTorch.implementation.capsule_device op _ hoffer,
      LibTorch.implementation_name.2.2, Config.device_of_maintained hbackend]
      at hcdevice
    cases hcdevice
  · rw [LibTorch.generatedImplementation.capsule_device op _ hoffer,
      LibTorch.generatedImplementation_name.2.2, Config.device_of_maintained hbackend]
      at hcdevice
    cases hcdevice
  · obtain ⟨contract, hcontract, hcapsule⟩ := Option.map_eq_some_iff.mp hoffer
    exact ⟨hoffer, Backend.Reference.implementation.capsule_provider op _ hoffer,
      Backend.Reference.implementation.capsule_device op _ hoffer, contract, hcontract,
      hcapsule.symm⟩

/-- On the maintained CUDA profile, a capsule `c` that `s.selectedCapsule op` can return is
offered for `op` by `LibTorch.implementation`, of provider `libTorch`, or by
`LibTorch.generatedImplementation`, of provider `torchLean`, on device `cuda`. -/
theorem selectedCapsule_of_cuda {s : Session α} {ins outs : List Port} {op : Op ins outs}
    {c : Backend.KernelCapsule} (hbackend : s.options.backend = .maintained .cuda)
    (h : MonadAttach.CanReturn (s.selectedCapsule op) c) :
    (LibTorch.implementation.capsule? op = some c ∨
        LibTorch.generatedImplementation.capsule? op = some c) ∧
      (c.provider = .libTorch ∨ c.provider = .torchLean) ∧ c.device = .cuda := by
  obtain ⟨k, hplan, rfl, -, hcdevice⟩ := selectedCapsule_sound h
  obtain ⟨-, -, ⟨impl, himpl, hoffer⟩, -, -⟩ := Config.planOp_sound rfl hplan
  rw [Config.implementations_of_maintained hbackend] at himpl
  simp only [Backend.Registry.maintained, List.mem_toArray, List.mem_cons, List.not_mem_nil,
    or_false] at himpl
  rcases himpl with rfl | rfl | rfl
  · refine ⟨.inl hoffer, .inl ?_, ?_⟩
    · rw [LibTorch.implementation.capsule_provider op _ hoffer]
      exact LibTorch.implementation_name.2.1
    · rw [LibTorch.implementation.capsule_device op _ hoffer]
      exact LibTorch.implementation_name.2.2
  · refine ⟨.inr hoffer, .inr ?_, ?_⟩
    · rw [LibTorch.generatedImplementation.capsule_provider op _ hoffer]
      exact LibTorch.generatedImplementation_name.2.1
    · rw [LibTorch.generatedImplementation.capsule_device op _ hoffer]
      exact LibTorch.generatedImplementation_name.2.2
  · rw [Backend.Reference.implementation.capsule_device op _ hoffer,
      Config.device_of_maintained hbackend] at hcdevice
    cases hcdevice

/-- `runsOnCUDA tag c = .ok false` exactly when `c` has provider `reference` and device `cpu`. -/
theorem runsOnCUDA_eq_ok_false_iff {tag : String} {c : Backend.KernelCapsule} :
    runsOnCUDA tag c = .ok false ↔ c.provider = .reference ∧ c.device = .cpu := by
  unfold runsOnCUDA
  split
  · next h =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    simp [h, pure, Except.pure]
  · next h₁ =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h₁
    split
    · exact iff_of_false (by simp [pure, Except.pure]) h₁
    · exact iff_of_false (fun h => nomatch h) h₁

/-- `runsOnCUDA tag c = .ok true` exactly when `c` has provider `libTorch` or `torchLean` and
device `cuda`. -/
theorem runsOnCUDA_eq_ok_true_iff {tag : String} {c : Backend.KernelCapsule} :
    runsOnCUDA tag c = .ok true ↔
      (c.provider = .libTorch ∨ c.provider = .torchLean) ∧ c.device = .cuda := by
  unfold runsOnCUDA
  split
  · next h =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    simp [h, pure, Except.pure]
  · next h₁ =>
    split
    · next h₂ =>
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h₂
      exact iff_of_true rfl h₂
    · next h₂ =>
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h₂
      exact iff_of_false (fun h => nomatch h) h₂

variable [Context α] [Op.Capabilities α]

/-- `s.recordApply name op args`, for an operator whose first output is a value port, is
`s.recordCPU` of the step that sends a tape `t` to `(t', .ok (t.size, o.2))` when
`Tape.apply t name op args = .ok (t', o)` and to `(t, .error e)` when it is `.error e`: the value
output is the appended node `t.size`. -/
theorem recordApply_eq_recordCPU {s : Session α} {sh : Shape} {ins rest : List Port}
    {name : String} {op : Op ins (.value sh :: rest)}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} :
    s.recordApply name op args = s.recordCPU fun t =>
      match Tape.apply t name op args with
      | Except.ok (t', o) => (t', Except.ok (t.size, o.2))
      | Except.error e => (t, Except.error e) := by
  unfold recordApply
  congr 1
  funext t
  cases h : Tape.apply t name op args with
  | error e => rfl
  | ok r =>
    obtain ⟨t', o⟩ := r
    have ho : o.1 = t.size := by
      cases hc : op.check with
      | error e => rw [Tape.apply_of_check_eq_error hc] at h; cases h
      | ok u =>
        cases u
        cases hs : op.rule? (α := α) with
        | none => rw [Tape.apply_of_rule?_eq_none hc hs] at h; cases h
        | some rule =>
          cases hxs : Tape.Args.read t ins args with
          | error e => rw [Tape.apply_of_read_eq_error hc hs hxs] at h; cases h
          | ok xs =>
            rw [Tape.apply_value h hs hxs]
            rfl
    change (t', Except.ok o) = (t', Except.ok (t.size, o.2))
    rw [← ho]
    rfl

variable [TensorTransfer α]

/-- On a capsule of provider `reference` and device `cpu`, `s.recordSelected name c op args checks`
runs `checks`, records `op` on the CPU tape with `s.recordApply` and returns its outputs as outputs
of the session (`Session.outputs`). -/
theorem recordSelected_of_reference_cpu {s : Session α} {ins outs : List Port} {name : String}
    {c : Backend.KernelCapsule} {op : Op ins outs}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins} {checks : IO Unit}
    (hprovider : c.provider = .reference) (hdevice : c.device = .cpu) :
    s.recordSelected name c op args checks = (do
      checks
      let ids ← s.recordApply name op (Args.cpu ins args)
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold recordSelected
  rw [runsOnCUDA_eq_ok_false_iff.mpr ⟨hprovider, hdevice⟩, IO.ofExcept_ok, pure_bind]
  rfl

/-- On a capsule of provider `libTorch` or `torchLean` and device `cuda`,
`s.recordSelected name c op args checks` takes the CUDA entry `s.cudaEntry c op`, runs `checks`,
records the entry on the CUDA tape and returns its outputs as outputs of the session
(`Session.outputs`). -/
theorem recordSelected_of_cuda {s : Session α} {ins outs : List Port} {name : String}
    {c : Backend.KernelCapsule} {op : Op ins outs}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins} {checks : IO Unit}
    (hprovider : c.provider = .libTorch ∨ c.provider = .torchLean) (hdevice : c.device = .cuda) :
    s.recordSelected name c op args checks = (do
      let kernel ← s.cudaEntry c op
      checks
      let parents ← Args.cuda ins args
      let ids ← s.recordCUDAIO fun tape =>
        kernel.record tape name (TensorTransfer.dtype (α := α)) parents
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold recordSelected
  rw [runsOnCUDA_eq_ok_true_iff.mpr ⟨hprovider, hdevice⟩, IO.ofExcept_ok, pure_bind]
  rfl

/-- When `runsOnCUDA` rejects the capsule with `e`, `s.recordSelected name c op args checks` throws
`IO.userError e`. -/
theorem recordSelected_of_runsOnCUDA_eq_error {s : Session α} {ins outs : List Port}
    {name : String} {c : Backend.KernelCapsule} {op : Op ins outs}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins} {checks : IO Unit} {e : String}
    (h : runsOnCUDA (Op.encode ⟨ins, outs, op⟩).tag c = .error e) :
    s.recordSelected name c op args checks = throw (IO.userError e) := by
  unfold recordSelected
  rw [h, IO.ofExcept_error, EIO.throw_bind]
  rfl

/-- On the maintained CPU profile, with no operators of the session's owner,
`s.apply name op args` validates the references, selects the capsule of `op`, records `op` on the
CPU tape with `s.recordApply` and returns its outputs as outputs of the session. -/
theorem apply_of_cpu {s : Session α} {ins outs : List Port} {name : String} {op : Op ins outs}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins}
    (hbackend : s.options.backend = .maintained .cpu) (hoperators : s.operators? = none) :
    s.apply name op args = (do
      s.validateRefIdentities (Args.identities ins args)
      let _ ← s.selectedCapsule op
      let ids ← s.recordApply name op (Args.cpu ins args)
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold apply
  simp only [hoperators]
  congr 1
  funext u
  apply WeaklyLawfulMonadAttach.bind_congr_of_canReturn
  intro c hc
  obtain ⟨-, hprovider, hcdevice, -⟩ := selectedCapsule_of_cpu hbackend hc
  rw [recordSelected_of_reference_cpu hprovider hcdevice, pure_bind]

/-- On the maintained CUDA profile, with no operators of the session's owner,
`s.apply name op args` validates the references, selects the capsule of `op`, takes its CUDA
entry, records the entry on the CUDA tape and returns its outputs as outputs of the session. -/
theorem apply_of_cuda {s : Session α} {ins outs : List Port} {name : String} {op : Op ins outs}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins}
    (hbackend : s.options.backend = .maintained .cuda) (hoperators : s.operators? = none) :
    s.apply name op args = (do
      s.validateRefIdentities (Args.identities ins args)
      let capsule ← s.selectedCapsule op
      let kernel ← s.cudaEntry capsule op
      let parents ← Args.cuda ins args
      let ids ← s.recordCUDAIO fun tape =>
        kernel.record tape name (TensorTransfer.dtype (α := α)) parents
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold apply
  simp only [hoperators]
  congr 1
  funext u
  apply WeaklyLawfulMonadAttach.bind_congr_of_canReturn
  intro c hc
  obtain ⟨-, hprovider, hcdevice⟩ := selectedCapsule_of_cuda hbackend hc
  rw [recordSelected_of_cuda hprovider hcdevice]
  simp only [pure_bind]

/-- On the maintained CPU profile, `s.applyRandom name operator seed args` validates the
references, reads the key `key` of the next draw for `seed` (`peekRandomKey`), selects the capsule
of `op := operator key`, takes the draw (`advanceRandomKey`), records `op` on the CPU tape with
`s.recordApply` and returns its outputs as outputs of the session. -/
theorem applyRandom_of_cpu {s : Session α} {ins outs : List Port} {name : String}
    {operator : UInt64 → Op ins outs} {seed : Nat}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins}
    (hbackend : s.options.backend = .maintained .cpu) :
    s.applyRandom name operator seed args = (do
      s.validateRefIdentities (Args.identities ins args)
      let key ← s.peekRandomKey seed
      let op := operator key
      let _ ← s.selectedCapsule op
      s.advanceRandomKey
      let ids ← s.recordApply name op (Args.cpu ins args)
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold applyRandom
  have hne : s.options.isCUDA = false := by
    show (s.options.device == .cuda) = false
    rw [Config.device_of_maintained hbackend]; rfl
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  congr 1
  funext u
  congr 1
  funext key
  apply WeaklyLawfulMonadAttach.bind_congr_of_canReturn
  intro c hc
  obtain ⟨-, hprovider, hcdevice, -⟩ := selectedCapsule_of_cpu hbackend hc
  rw [recordSelected_of_reference_cpu hprovider hcdevice]

/-- On the maintained CUDA profile, `s.applyRandom name operator seed args` validates the
references, reads the key `key` of the next draw for `seed` (`peekRandomKey`), reads the CUDA
tape, selects the capsule of `op := operator key`, takes its CUDA entry, takes the draw
(`advanceRandomKey`), records the entry on the CUDA tape and returns its outputs as outputs of the
session. -/
theorem applyRandom_of_cuda {s : Session α} {ins outs : List Port} {name : String}
    {operator : UInt64 → Op ins outs} {seed : Nat}
    {args : Port.Args (TensorRef α) (Tensor α ·) ins}
    (hbackend : s.options.backend = .maintained .cuda) :
    s.applyRandom name operator seed args = (do
      s.validateRefIdentities (Args.identities ins args)
      let key ← s.peekRandomKey seed
      let op := operator key
      let _ ← s.cudaTape
      let capsule ← s.selectedCapsule op
      let kernel ← s.cudaEntry capsule op
      s.advanceRandomKey
      let parents ← Args.cuda ins args
      let ids ← s.recordCUDAIO fun tape =>
        kernel.record tape name (TensorTransfer.dtype (α := α)) parents
      s.outputs outs ids : IO (Port.Outs (TensorRef α) outs)) := by
  unfold applyRandom
  have hcuda : s.options.isCUDA = true := by
    show (s.options.device == .cuda) = true
    rw [Config.device_of_maintained hbackend]; rfl
  simp only [hcuda, ↓reduceIte]
  congr 1
  funext u
  congr 1
  funext key
  congr 1
  funext tape
  apply WeaklyLawfulMonadAttach.bind_congr_of_canReturn
  intro c hc
  obtain ⟨-, hprovider, hcdevice⟩ := selectedCapsule_of_cuda hbackend hc
  rw [recordSelected_of_cuda hprovider hcdevice]

end TorchLean.Session

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.NumericalCertificate.Contracts
public import TorchLean.NN.Backend.Graph

/-!
# Backend-linked graph numerical certificates

Certificate data for a graph, its link to the backend kernel plan, and the functions that generate,
check and execute certificates. A raw certificate is untrusted: `check` rebuilds its range rows and
kernel-plan audit from the graph and its source intervals, and accepts it only when its profile
name, every row and the audit match the rebuilt ones. Acceptance is a statement about the
floating-point interval computation. That the rows enclose the real values of the graph must be
proved separately, as a `RealEnclosure`; with it, a replay that passes `execute` satisfies a
per-node error bound (`CheckedExecution.errorTrace`).

Certificates are indexed by the carrier of a binary format of FloatLib (`ConfiguredCarrier`):
`NumericalCertificate (Binary 8 23)` is a binary32 certificate, whose rows `execute` checks a
binary32 replay against, and `NumericalCertificate (Binary 5 10)` a binary16 one.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean

open FloatLib.Floats.Formats.BinaryInterchange
open NumericalCertificate (ConfiguredCarrier)

variable {α : Type} {format : FloatFormat} {storage : Configured.StoragePlan format} {code : Type}
    [ConfiguredCarrier α format storage code] [ExecFloat.ModelCodec storage (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code storage)

/-! ## Backend-linked graph certificates -/

section
open TorchLean.NumericalCertificate
open TorchLean.Backend

/-- Untrusted certificate data in the format of `α`.

The `audit` field records what kernel selection chose. The checker replans the graph under
`profileName` and compares the complete audit, so an artifact cannot choose its own provider,
trust level or evidence classification.
-/
structure NumericalCertificate (α : Type) [ConfiguredCarrier α format storage code] where
  /-- Backend profile the artifact claims to have been planned under. -/
  profileName : String
  /-- Interval assumptions on the graph's external sources. -/
  sources : Array (SourceRange α)
  /-- Claimed range rows, one per node, which the checker replays and compares. -/
  ranges : Array (NodeRange α)
  /-- Claimed kernel-plan audit, which the checker compares with the plan it rebuilds. -/
  audit : KernelPlan

end

namespace NumericalCertificate
open Backend
open IR

/-- A one-line summary: the profile name, the numbers of source and range rows, and the capsule
names of the audit. -/
instance instReprNumericalCertificate : Repr (NumericalCertificate α) where
  reprPrec certificate _ := Std.Format.text <|
    s!"NumericalCertificate(profile={certificate.profileName}, " ++
      s!"sources={certificate.sources.size}, ranges={certificate.ranges.size}, " ++
      s!"capsules={repr certificate.audit.capsuleNames})"

/-- Obtain an accepted kernel plan or report the acceptance-gate failures. -/
def acceptedPlan (profile : Profile) (graph : Graph) :
    Except String AcceptedGraphKernelPlan := do
  match <- graph.accept profile with
  | .accepted plan => pure plan
  | .rejected _ failures =>
      throw (s!"numerical certificate: backend profile {profile.name} rejected the graph: " ++
        s!"{repr failures}")

/-- The canonical reconstruction of the certificate of `graph` under `profile` from the source
assumptions `claimed`, with the equations that produced each part: the checked source index
(`checkSources`), the accepted kernel plan (`acceptedPlan`) and the range trace
(`buildRangeTrace`). -/
structure Reconstruction (profile : Profile) (graph : Graph) (claimed : Array (SourceRange α)) where
  /-- Source assumptions whose interval endpoints have been proved finite and ordered, by node
  id. -/
  sources : Array (Option (CheckedSourceRange α))
  /-- The kernel plan accepted when `graph` is replanned under `profile`. -/
  plan : AcceptedGraphKernelPlan
  /-- The canonical node-by-node range trace. -/
  ranges : Array (CheckedNodeRange α)
  /-- The source index is the one `checkSources` builds from `claimed`. -/
  sources_eq : checkSources graph claimed = .ok sources
  /-- The plan is the one `profile` accepts for `graph`. -/
  plan_eq : acceptedPlan profile graph = .ok plan
  /-- The trace is the one the range transfers build from the sources and the plan. -/
  ranges_eq : buildRangeTrace graph sources plan = .ok ranges

/-- Reconstruct the certificate of `graph` under `profile` from the source assumptions `claimed`.
`generateChecked` and `check` both call it once. -/
def reconstruct (profile : Profile) (graph : Graph) (claimed : Array (SourceRange α)) :
    Except String (Reconstruction profile graph claimed) :=
  match hsources : checkSources graph claimed with
  | .error err => .error err
  | .ok sources =>
      match hplan : acceptedPlan profile graph with
      | .error err => .error err
      | .ok plan =>
          match hranges : buildRangeTrace graph sources plan with
          | .error err => .error err
          | .ok ranges =>
              .ok
                { sources
                  plan
                  ranges
                  sources_eq := hsources
                  plan_eq := hplan
                  ranges_eq := hranges }

/-- A certificate accepted by `check`. It contains the profile and graph it was checked against,
the untrusted artifact `raw`, the reconstruction `reconstruction` from the artifact's source
intervals, and proofs that the two agree: the artifact names the profile, its range rows equal the
reconstructed rows (node id, shape, rule and bitwise-equal endpoints, `isSameRangeTrace`), and its
kernel-plan audit equals the audit of the plan the checker selected.

Checker soundness is therefore an equality: an accepted artifact is the canonical certificate that
the range transfers and the backend profile compute from its own source intervals, so it cannot
choose its own rows, kernels or trust level. Each reconstructed row has finite, ordered endpoints.
Acceptance does not prove that the rows enclose the real values of the graph; that is a separate
proof obligation, carried by `RealEnclosure`. -/
structure Checked (α : Type) [ConfiguredCarrier α format storage code] where
  /-- The backend profile the checker replanned the graph under. -/
  profile : Profile
  /-- The graph whose ranges and kernel plan the checker reconstructed. -/
  graph : Graph
  /-- The untrusted artifact supplied to the checker, retained for inspection and serialization. -/
  raw : NumericalCertificate α
  /-- The canonical reconstruction from the artifact's source assumptions. -/
  reconstruction : Reconstruction profile graph raw.sources
  /-- The artifact names the checker's profile. -/
  profile_match : raw.profileName = profile.name
  /-- Proof that the reconstructed trace matches every range row claimed by `raw`. -/
  isSameRangeTrace_eq_true : isSameRangeTrace reconstruction.ranges raw.ranges = true
  /-- Proof that the accepted plan's audit is the one stored in `raw`. -/
  audit_eq : reconstruction.plan.audit = raw.audit

/-- A checked certificate prints as its raw artifact `raw`. -/
instance instReprChecked : Repr (Checked α) where
  reprPrec certificate _ := repr certificate.raw

/-- The canonical range trace of a checked certificate. -/
abbrev Checked.ranges (certificate : Checked α) : Array (CheckedNodeRange α) :=
  certificate.reconstruction.ranges

/-- Convert an accepted kernel plan and checked range trace into raw certificate data. -/
def ofCheckedTrace (profile : Profile) (sources : Array (SourceRange α))
    (ranges : Array (CheckedNodeRange α)) (plan : AcceptedGraphKernelPlan) :
    NumericalCertificate α :=
  { profileName := profile.name
    sources
    ranges := eraseRangeTrace ranges
    audit := plan.audit }

/-- Generate a certificate and check it at once: the reconstruction from `sources`, and the raw
artifact read off it by `ofCheckedTrace`, which matches it by construction. -/
def generateChecked (profile : Profile) (graph : Graph) (sources : Array (SourceRange α)) :
    Except String (Checked α) := do
  let reconstruction <- reconstruct profile graph sources
  pure
    { profile
      graph
      raw := ofCheckedTrace profile sources reconstruction.ranges reconstruction.plan
      reconstruction
      profile_match := rfl
      isSameRangeTrace_eq_true := isSameRangeTrace_eraseRangeTrace reconstruction.ranges
      audit_eq := rfl }

/-- Generate a canonical certificate with the range transfers of the graph's operators: the raw
artifact of `generateChecked`. -/
def generate (profile : Profile) (graph : Graph) (sources : Array (SourceRange α)) :
    Except String (NumericalCertificate α) :=
  (·.raw) <$> generateChecked profile graph sources

/-- Check an untrusted certificate against the range transfers of the graph's operators: the
reconstruction from its source assumptions, compared with its profile, every claimed row and its
audit. -/
def check (profile : Profile) (graph : Graph) (raw : NumericalCertificate α) :
    Except String (Checked α) := do
  if hprofile : raw.profileName = profile.name then
    let reconstruction <- reconstruct profile graph raw.sources
    if hRanges : isSameRangeTrace reconstruction.ranges raw.ranges then
      if hAudit : reconstruction.plan.audit = raw.audit then
        pure
          { profile
            graph
            raw
            reconstruction
            profile_match := hprofile
            isSameRangeTrace_eq_true := hRanges
            audit_eq := hAudit }
      else
        throw "numerical certificate: backend audit differs from the plan selected by the checker"
    else
      throw "numerical certificate: node ranges differ from canonical outward-rounded propagation"
  else
    throw (s!"numerical certificate: profile mismatch; artifact names {raw.profileName}, " ++
      s!"checker uses {profile.name}")

/-- The value of every node of `graph` on `inputs`, in node order: the tensor of scalars each node
produces at its one output, or an error at a node with another output. -/
@[noinline, nospecialize]
def nodeValues {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    (graph : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) :
    Except String (Array (SomeTensor α)) := do
  let outputs <- graph.run payload inputs
  outputs.mapIdxM fun id values =>
    match values with
    | [⟨⟨.value, s⟩, x⟩] => pure ⟨s, x⟩
    | [⟨⟨.frozen, s⟩, x⟩] => pure ⟨s, x⟩
    | [⟨⟨.detached, s⟩, x⟩] => pure ⟨s, x⟩
    | _ => throw s!"numerical certificate: node {id} does not produce one tensor of scalars"

/-- A bit-level run of a checked certificate's graph in its format, on a payload and inputs, in
which every node value is finite and lies in its checked range row. `execute` builds it. -/
structure CheckedExecution (α : Type) [ConfiguredCarrier α format storage code] where
  /-- The checked certificate whose range trace the run is checked against. -/
  certificate : Checked α
  /-- Constants and custom programs of the run, in the format. -/
  payload : Payload Value
  /-- Graph inputs of the run, in the format. -/
  inputs : List (ErasedValue Value)
  /-- Bit-level node values, in graph order. -/
  values : Array (SomeTensor Value)
  /-- Evidence that `values` is exactly the run of the graph in the format on `payload` and
  `inputs`. -/
  run_eq : nodeValues certificate.graph payload inputs = .ok values
  /-- Proof that every node value lies in its checked range row. -/
  isWithinRanges_eq_true : isWithinRanges certificate.ranges values = true

/-- Execute the certificate's graph in its format and check every intermediate tensor against its
range row.

The replay is a bit-level reference for imported runtime artifacts. The backend audit lists the
capsules and numerical policies selected when the graph is replanned, so it records no runtime
provenance and cannot show that those kernels produced imported values.
-/
def execute (payload : Payload Value) (inputs : List (ErasedValue Value))
    (certificate : Checked α) : Except String (CheckedExecution α) :=
  match hrun : nodeValues certificate.graph payload inputs with
  | .error err => .error err
  | .ok values =>
      if h : isWithinRanges certificate.ranges values then
        .ok
          { certificate
            payload
            inputs
            values
            run_eq := hrun
            isWithinRanges_eq_true := h }
      else
        .error "numerical certificate: graph replay produced a value outside the certified range"

/-- A proof that the real-valued run of the certificate's graph lies in its checked rows.

`check` only recomputes the outward-rounded interval transfers; it proves nothing about the real
operators. This structure is that missing statement for one real payload and input list: the real
node trace and a proof that each node's value has the row's shape and lies in the row's interval.
Keeping it separate means acceptance of the interval computation is never read as a theorem about
the real graph. -/
structure RealEnclosure (certificate : Checked α) where
  /-- Real-valued constants and custom programs used by the graph execution. -/
  payload : Payload Real
  /-- Real-valued graph inputs. -/
  inputs : List (ErasedValue Real)
  /-- Complete real-valued node trace, in graph order. -/
  values : Array (SomeTensor Real)
  /-- Evidence that `values` is exactly the graph's execution trace. -/
  nodeValues_eq_ok : nodeValues certificate.graph payload inputs = .ok values
  /-- Pointwise evidence that every real node value lies in its checked interval. -/
  enclosed : ArraysRelated SomeTensorEnclosed certificate.ranges values

namespace CheckedExecution

/-- If a replay in the format passed `execute` and the real run satisfies `RealEnclosure`, then at
every node and every entry the decoded replayed value is within the width of the node's interval of
the real value (`ErrorTrace`). The proof only uses that both values lie in the same interval, so
the two runs may have different payloads and inputs (`run_eq` and `RealEnclosure.nodeValues_eq_ok`
record them). The theorem says nothing about which native kernels produced any value. -/
theorem errorTrace (execution : CheckedExecution α)
    (exact : RealEnclosure execution.certificate) :
    ErrorTrace execution.certificate.ranges exact.values execution.values :=
  ErrorTrace.of_check exact.enclosed execution.isWithinRanges_eq_true

end CheckedExecution

end NumericalCertificate
end TorchLean

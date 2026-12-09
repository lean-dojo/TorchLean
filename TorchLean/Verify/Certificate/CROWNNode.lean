/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.ExecCROWN
public import TorchLean.Verify.Certificate.IBPNode
public import TorchLean.Verify.Certificate.FiniteArtifact.Semantics

/-!
# Per-node α-CROWN certificates

Per-node α-CROWN certificates on graphs of registered operators (`TorchLean.IR.Graph`), with
optional ReLU phases: the safety verdict `check` and the replay diagnostic `replayDiagnostic`.

`check` reads a certificate and decides it with `TorchLean.Certificate.FiniteArtifact.isAccepted`
(`verdict_isAccepted_iff`). The graph must compute one vector input followed by linear layers and
ReLU nodes, its nodes in any order, each operand read by its reference. `FiniteArtifact.isAccepted`
decodes the affine entries of the input node and of each `Op.linear` and `Op.relu` node of that
chain as exact rational values, and ignores the others, those of the weight and bias constants among
them. Over the input box, the input's entry must dominate the identity, each other decoded entry
must dominate the exact transfer of its parent's entry, and the requested output inequalities must
hold on the output's bounds. `FiniteArtifact.isAccepted_graph_sound` then proves the inequalities
for every real input in the box, on the graph evaluated in real arithmetic on the exact values of
its binary32 constants. `check` rejects every other graph.

`replayDiagnostic` mirrors `TorchLean.Certificate.IBPNode` for the affine bounds of a CROWN/DeepPoly
pass, with optional α-parameters for the ReLU lower relaxation (α-CROWN). Lean replays each node
from its own entries of the earlier nodes with the forward affine pass
`TorchLean.CROWN.Op.alphaStep?` on its authoritative IBP trace and the certificate's α vectors and
phases. The pass has its own rule for the input (the identity), a constant (its constant forms),
detach, a linear map with constant weight and bias, ReLU with its α and phases, a sum over every
axis and reshape. Every other operator, the scaled matrix product `.scaledMatmul` among them, gets
the constant forms of its IBP box, except the matrix product `.matmul` and custom operators, which
have no affine bound, so `replayDiagnostic` reports every certificate of a graph with such a node
whose output `0` is at a scalar port. A node whose output `0` is not at a scalar port has neither an
interval nor an affine bound.

The ReLU rule takes its lines from Eq. (5) of α-CROWN (Sec. 2.3), so an unstable neuron gets
`y = α z` below and the triangle's chord above. Lean never optimizes α. It uses the certificate's
vector, after `parseAlphaVec?` has rejected any entry outside `[0, 1]`, and
`ReLU.defaultAlphaVector` at a ReLU whose `alpha` entry is `null`.

Certificate JSON format:

```json
{
  "ctx": { "inputId": 0, "inputDim": 2 },
  "ibp": [ null | { "lo": [...], "hi": [...] }, ... ],
  "crown": [
    null |
      {
        "loA": [[...], ...], "loC": [...],
        "hiA": [[...], ...], "hiC": [...]
      },
    ...
  ],
  "alpha": [ null | [...], ... ],          // optional per-node ReLU α vector
  "phases": [ null | [-1,0,1,...], ... ]  // optional per-node ReLU phases
}
```

`ctx`, `crown` and `alpha` are the safety payload (`CROWNNode`, read by `parse`), the only fields
that `check` decodes. `ibp` and `phases` are the trace (`CROWNNode.Trace`, read by `Trace.parse`),
which only `replayDiagnostic` reads, so a certificate without `ibp` or with malformed phases gets
the verdict of the same payload.

A phase is `-1` (inactive, $z\leq0$), `0` (unconstrained) or `1` (active, $0\leq z$), and the
replay uses it only when the IBP pre-activation interval already proves it. Phases therefore carry
no information beyond IBP: with none given the replay is plain α-CROWN, and with phases it is
α-CROWN with those ReLUs fixed. No β multipliers or branch splits run.

Trust boundary notes:
- The certificate is untrusted. `check` accepts it only if `FiniteArtifact.isAccepted` does, which
  rejects an infinite or NaN coefficient in every entry it decodes.
- `replayDiagnostic` reports where the binary32 affine transcript differs from Lean's replay. The
  replay rounds each sum, product and quotient to nearest, so a transcript equal to it need not
  enclose the graph, and agreement is not a safety verdict. After the layers `h = x + 1` and
  `y = h + 2 ^ -24` at `x = -1`, where `y = 2 ^ -24`, the replayed upper form of `y` is `x + 1`,
  which is `0` there. On `y = relu x` over `[-M, M]`, with `M` the largest finite value,
  `M - (-M)` overflows and the replayed upper form of `y` is `0`, below `relu M = M`.
  `TorchLeanTest.Verification.CertificateVerdict` gives a linear/ReLU chain whose replay table
  agrees with the replay, while `check` rejects it: an upper form lies below the real output.
- Each coefficient stands for its binary32 value, the decimal rounded to nearest as in IEEE 754-2019
  section 5.12 (see `NodeReplay`), so `1e39` reads as `+∞`. An offset may be the infinity that
  bounds nothing on its side, `-∞` in `loC` and `+∞` in `hiC` (written `-1e39` and `1e39`), and
  like every coefficient it must equal Lean's replay bit for bit in `replayDiagnostic`. Infinite
  matrix entries and an offset at the other infinity are rejected when read.
  `TorchLeanTest.Verification.CertificatePreconditions.boundary` checks each of these cases with
  `±1e39`.
- A transcendental operator has the constant forms of its IBP box, a rational enclosure of its
  image rounded outward to binary32, so the replay uses no libm result.

References:
- α-CROWN: Xu et al., "Fast and Complete: Enabling Complete Neural Network Verification with Rapid
  and Massively Parallel Incomplete Verifiers", ICLR 2021, arXiv:2011.13824, Sec. 2.3, Eq. (5).
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)


namespace TorchLean.Certificate.CROWNNode

open CROWN
open Graph
open NodeReplay
open TorchLean.Tensor

/-!
## The replay diagnostic

The helpers of the replay diagnostic parse the artifact, run Lean's binary32 replay
(`CROWN.Op.tabulate` of `replayStep`), compare each affine entry bit for bit with Lean's entry at
its node and test the parent and shape requirements, in one traversal
(`NodeReplay.replayReports`). An empty diagnostic means that the certificate's affine table is
Lean's (`replayAgrees_spec`). Agreement does not imply an enclosure for real inputs, because the
replay rounds to nearest.
-/

/-- Read the safety payload of a CROWN node certificate for graph `G` from JSON on disk
(`parse`), without its trace. -/
def read (G : IR.Graph) (path : String) : IO CROWNNode := do
  parse (G.nodes.map outputSize)
    (← DecimalJson.readObjectFile path)

/-- Whether node `id` of `G` reads only outputs of earlier nodes, with an entry in `cert` at every
node that a reference to scalar values names. An input or constant node reads nothing and passes. -/
def isParentTraceAvailable {β : Type} (G : IR.Graph) (cert : Array (Option β)) (id : Nat) : Bool :=
  match G.nodes[id]? with
  | none => false
  | some (.op _ refs) => refs.all fun r =>
      match G.portBefore id r with
      | some p => !p.kind.isScalar || (cert[r.node]?).join.isSome
      | none => false
  | some _ => true

/--
The parent and shape requirements of the entry `entry` of node `id` of a CROWN affine certificate,
and of the bound `computed?` that Lean replayed there from its entries `crown`: how they fail,
`none` when they hold. The node must read only earlier nodes, with an entry in `crown` at each
scalar input. A node whose output `0` is not at a scalar port has no affine bound: its entry must be
`null`. At a scalar port the entry and `computed?` must both be present, with the certificate's
input dimension and the node's output size, so the node fails wherever Lean replays no bound, as
at `.matmul` and custom operators.
-/
def nodeShapeMismatch
    (G : IR.Graph)
    (crown : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23))))
    (ctx : AffineContext)
    (id : Nat)
    (entry computed? : Option (FlatAffineBounds (ExecFloat.Binary 8 23))) : Option String :=
  match G.nodes[id]? with
  | none => some s!"[CROWNNode] node {id}: out of bounds for graph with {G.nodes.size} nodes"
  | some node =>
    if !(isParentTraceAvailable G crown id) then
      some s!"[CROWNNode] node {id}: parent affine bounds missing or not topo"
    else if !(node.outs.head?.map (·.kind.isScalar)).getD false then
      if entry.isSome then
        some s!"[CROWNNode] node {id}: an affine bound for an output without scalar values"
      else
        none
    else
      let dim := outputSize node
      match entry, computed? with
      | none, _ => some s!"[CROWNNode] node {id}: certificate missing (null)"
      | _, none => some s!"[CROWNNode] node {id}: Lean propagation produced no affine bound"
      | some certB, some leanB =>
        if certB.inDim ≠ ctx.inputDim then
          some (s!"[CROWNNode] node {id}: cert inDim {certB.inDim} ≠ " ++
            s!"ctx.inputDim {ctx.inputDim}")
        else if certB.outDim ≠ dim then
          some s!"[CROWNNode] node {id}: cert outDim {certB.outDim} ≠ output size {dim}"
        else if leanB.outDim ≠ dim then
          some s!"[CROWNNode] node {id}: Lean outDim {leanB.outDim} ≠ output size {dim}"
        else
          none

/--
Compare the entry `entry` of node `id` with the bound `computed?` that Lean replayed there: the
requirements of `nodeShapeMismatch`, then bitwise binary32 equality of the transcript. The result
is how the entry differs, `none` when it is the replay (`nodeMismatch_eq_none`).
-/
def nodeMismatch
    (G : IR.Graph)
    (crown : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23))))
    (ctx : AffineContext)
    (id : Nat)
    (entry computed? : Option (FlatAffineBounds (ExecFloat.Binary 8 23))) : Option String :=
  match nodeShapeMismatch G crown ctx id entry computed? with
  | some failure => some failure
  | none =>
    if entry = computed? then
      none
    else
      match entry, computed? with
      | some certB, some leanB =>
        some (s!"[CROWNNode] mismatch at node {id}\n" ++
          s!"  cert: {prettyAffineBounds certB}\n  lean: {prettyAffineBounds leanB}")
      | _, _ => some s!"[CROWNNode] node {id}: the entry is not Lean's replay"

/-- An entry that `nodeMismatch` does not report is Lean's replay. -/
theorem nodeMismatch_eq_none {G : IR.Graph}
    {crown : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23)))}
    {ctx : AffineContext} {id : Nat}
    {entry computed? : Option (FlatAffineBounds (ExecFloat.Binary 8 23))}
    (h : nodeMismatch G crown ctx id entry computed? = none) : entry = computed? := by
  unfold nodeMismatch at h
  split at h
  · cases h
  · by_contra hne
    simp only [hne, ↓reduceIte] at h
    split at h <;> cases h

/-- The diagnostics of node `id`: whether its IBP entry passes `IBPNode.checkNode` (a box
containing Lean's authoritative interval at a scalar output) and how its affine entry `entry`
differs from Lean's entry `computed?` (`nodeMismatch`, with the parents read in `replay`). -/
def nodeReport (G : IR.Graph)
    (authoritativeIbp : Array (Option (FlatBox (ExecFloat.Binary 8 23))))
    (cert : CROWNNode) (trace : Trace)
    (replay : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23)))) (id : Nat)
    (entry computed? : Option (FlatAffineBounds (ExecFloat.Binary 8 23))) : List String :=
  (IBPNode.checkNode G authoritativeIbp trace.ibp id).toList ++
    (nodeMismatch G replay cert.ctx id entry computed?).toList

/-- The replay of a parsed certificate at a node, from the replayed entries of the earlier nodes:
α-CROWN with its α vectors, and with the ReLU phases of its trace if any. Lean's table is
`CROWN.Op.tabulate` of it. -/
def replayStep (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (authoritativeIbp : Array (Option (FlatBox (ExecFloat.Binary 8 23))))
    (cert : CROWNNode) (trace : Trace) :
    Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23))) → Nat →
      Option (FlatAffineBounds (ExecFloat.Binary 8 23)) :=
  fun replay id =>
    CROWN.Op.alphaStep? G P authoritativeIbp cert.alpha trace.phases replay cert.ctx id

/--
The node diagnostics of the replay of `cert` on graph `G` with the node step `step`: a line when
the certificate does not have one affine entry per node, then `nodeReport` at every node, in node
order, on the certificate's affine entry and Lean's. Lean's table is `CROWN.Op.tabulate step` over
the nodes of `G`, each entry the step on Lean's entries of the earlier nodes, and the traversal is
`replayReports` with the step that reads it, so a node is reported for its own entries alone. Its
emptiness with one affine entry per node is `replayAgrees` at `replayStep`.
-/
def mismatches (G : IR.Graph)
    (authoritativeIbp : Array (Option (FlatBox (ExecFloat.Binary 8 23))))
    (cert : CROWNNode) (trace : Trace)
    (step : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23))) → Nat →
      Option (FlatAffineBounds (ExecFloat.Binary 8 23))) : Array String :=
  let replay := CROWN.Op.tabulate step G.nodes.size
  let count := if cert.crown.size = G.nodes.size then [] else
    [s!"[CROWNNode] {cert.crown.size} affine entries for {G.nodes.size} nodes"]
  (count ++ replayReports G.nodes.size (fun _ id => replay[id]!) cert.crown
    (nodeReport G authoritativeIbp cert trace replay)).toArray

/--
Whether the certificate agrees with the replay: one affine entry per node and no node diagnostic
(`NodeReplay.replayAccepts` of `nodeReport` with Lean's table, `CROWN.Op.tabulate` of
`replayStep`). This is not a safety verdict. The replay rounds to nearest, so an agreeing upper
form can lie below its node's value.
-/
def replayAgrees
    (cert : CROWNNode) (trace : Trace) (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (authoritativeIbp : Array (Option (FlatBox (ExecFloat.Binary 8 23)))) : Bool :=
  let replay := CROWN.Op.tabulate (replayStep G P authoritativeIbp cert trace) G.nodes.size
  replayAccepts G.nodes.size (fun _ id => replay[id]!) cert.crown
    (nodeReport G authoritativeIbp cert trace replay)

/-- Agreement with the replay makes the certificate's affine table Lean's: the table that
`replayStep` computes node by node from its own entries of the earlier nodes. The equality is
bitwise, so it includes an offset that is the infinity bounding nothing on its side. -/
theorem replayAgrees_spec
    (cert : CROWNNode) (trace : Trace) (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (authoritativeIbp : Array (Option (FlatBox (ExecFloat.Binary 8 23))))
    (haccept : replayAgrees cert trace G P authoritativeIbp = true) :
    cert.crown = CROWN.Op.tabulate (replayStep G P authoritativeIbp cert trace) G.nodes.size := by
  have faithful : ∀ replay id entry computed?,
      nodeReport G authoritativeIbp cert trace replay id entry computed? = [] → entry = computed? :=
    fun _ _ _ _ h => by
      simp only [nodeReport, List.append_eq_nil_iff, Option.toList_eq_nil_iff] at h
      exact nodeMismatch_eq_none h.2
  obtain ⟨hsize, hentry⟩ := replayAccepts_spec _ _ _ _ (faithful _) haccept
  refine Array.ext (by rw [hsize, CROWN.Op.size_tabulate]) fun id h₁ h₂ => ?_
  have h : cert.crown[id]! = (CROWN.Op.tabulate _ _)[id]! := hentry id (hsize ▸ h₁)
  rwa [getElem!_pos cert.crown id h₁, getElem!_pos _ id h₂] at h

/--
The differences between the certificate at `path` and Lean's binary32 α-CROWN replay on graph `G`
with payload `P`, one input box per graph input index in `inputs`, one line per difference. This
is a diagnostic, not a safety verdict: `check` is the verdict.

The result is empty only when `G` passes `Graph.check`, `inputs` passes `BoundRun.isValidInputList`,
every constant node has its payload constant, and the node diagnostics `mismatches` are empty: the
IBP box of every scalar output contains Lean's authoritative recomputation, parents and dimensions
fit, and every affine entry is Lean's entry at its node. With the one entry per node that `parse`
reads, that is `replayAgrees`. The replay reads Lean's own IBP boxes, so the
certificate's boxes are only compared by containment. The file is read once and parsed as
the payload (`parse`) and its trace (`Trace.parse`). A file that does not parse raises the reader's
error.
-/
def replayDiagnostic (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (inputs : List (FlatBox (ExecFloat.Binary 8 23))) (path : String) : IO (Array String) := do
  if let .error e := G.check then
    return #[s!"[CROWNNode] graph rejected: {e}"]
  unless CROWN.BoundRun.isValidInputList G inputs do
    return #["[CROWNNode] an input box is missing, has the wrong size or has unordered bounds"]
  unless IBPNode.isConstantPayloadComplete G P do
    return #["[CROWNNode] a constant node has no payload constant at its port"]
  let top ← DecimalJson.readObjectFile path
  let cert ← parse (G.nodes.map outputSize) top
  let trace ← Trace.parse (G.nodes.map outputSize) top
  let authoritativeIbp := CROWN.Op.runIBP G P (CROWN.Op.inputSeeds G inputs)
  return mismatches G authoritativeIbp cert trace (replayStep G P authoritativeIbp cert trace)

/-!
## The safety verdict

`check` decides a certificate by `FiniteArtifact.isAccepted` (`verdict_isAccepted_iff`), and
`FiniteArtifact.isAccepted_graph_sound` turns acceptance into the requested inequalities for every
real input in the box. The verdict does not run the replay and does not parse the trace, the `ibp`
boxes and the phases.
-/

/--
The safety verdict on `cert` for graph `G` with payload `P`, the box `input` of graph input `0` and
the output inequalities `query`. The report accepts, with `Claim.exactRealSafety`, exactly when
`FiniteArtifact.isAccepted` does (`verdict_isAccepted_iff`), and then
`FiniteArtifact.isAccepted_graph_sound` proves the inequalities for every real input in the box. A
rejection says whether the artifact does not decode or fails `FiniteArtifact.Decoded.check`.
-/
def verdict (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (cert : CROWNNode)
    (query : FiniteArtifact.Query) : Report :=
  match FiniteArtifact.decode G P input cert query with
  | none =>
      .rejected ("[CROWNNode] not a finite vector linear/ReLU artifact: the graph, " ++
          "input box, certificate or query does not decode") #[]
  | some decoded =>
      if decoded.check then
        .accepted .exactRealSafety #["[CROWNNode] accepted: for every real input in the box, " ++
            "the exact-real graph meets every requested inequality " ++
            "(FiniteArtifact.isAccepted_graph_sound)"]
      else
        .rejected ("[CROWNNode] the decoded artifact fails " ++
            "FiniteArtifact.Decoded.check: a zero dimension, an unordered input box, an entry " ++
            "that does not dominate its exact transfer, or a failed margin") #[]

/-- The report of `verdict` accepts exactly when `FiniteArtifact.isAccepted` accepts. -/
theorem verdict_isAccepted_iff {G : IR.Graph} {P : IR.Payload (ExecFloat.Binary 8 23)}
    {input : FlatBox (ExecFloat.Binary 8 23)} {cert : CROWNNode}
    {query : FiniteArtifact.Query} :
    (verdict G P input cert query).isAccepted = true ↔
      FiniteArtifact.isAccepted G P input cert query = true := by
  unfold verdict FiniteArtifact.isAccepted
  cases FiniteArtifact.decode G P input cert query with
  | none => exact Iff.intro (fun h => by cases h) (fun h => by cases h)
  | some decoded =>
      dsimp only
      cases decoded.check
      · exact Iff.intro (fun h => by cases h) (fun h => by cases h)
      · exact Iff.intro (fun _ => rfl) (fun _ => rfl)

/--
Read the certificate at `path` for graph `G` and return `verdict` on it, with payload `P`, the box
`input` of graph input `0` and the output inequalities `query`. A file that does not parse raises
the reader's error.
-/
def check (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (query : FiniteArtifact.Query) (path : String) :
    IO Report := do
  return verdict G P input (← read G path) query

end TorchLean.Certificate.CROWNNode

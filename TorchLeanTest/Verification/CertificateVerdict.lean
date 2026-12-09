/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Builder
public import TorchLean.Verify.Certificate.CROWNNode
public meta import TorchLean.NN.IR.Builder
public meta import TorchLean.Verify.Certificate.CROWNNode

/-!
# The CROWN node verdict and the replay diagnostic

`CROWNNode.check` decides a certificate by `FiniteArtifact.isAccepted`, and agreement with the
binary32 α-CROWN replay is the separate diagnostic `CROWNNode.replayDiagnostic`. The checks:

- One artifact on which the replay and the verdict disagree. The graph is `y = a relu (a x)` with
  `a = 1 + 2 ^ -23`, the binary32 successor of `1`, on the box `1 ≤ x ≤ 2`, where `a x > 0`. The
  replay rounds `a a = 1 + 2 ^ -22 + 2 ^ -46` to nearest, to `1 + 2 ^ -22`, so its upper form
  `(1 + 2 ^ -22) x` lies below `y` on the whole box. The replay's own table agrees with the
  replay, and its upper form passes the margin of the claim `y ≤ 2 + 2 ^ -21`, which `x = 2`
  violates. The verdict rejects that table. The same table with the upper weight `1 + 3 * 2 ^ -23`
  differs from the replay, and the verdict accepts it with the true claim `y ≤ 3`, as exact-real
  safety (`Claim.exactRealSafety`), and rejects it with the false claim. Each entry is compared
  with Lean's own table (`CROWNNode.mismatches`): the first layer's entry raised the same way is
  reported, and so is the ReLU's entry replayed from it.
- The verdict follows operand references, not the node order: the graph with the weight and the
  bias of each layer swapped, the nodes reordered and a ReLU after the output decodes, with the
  input at node `1`, and gets the same verdicts.

- `FiniteArtifact.decodeAffine` reads every weight and bias of a layer as `Binary.toRat?` does at
  every stored entry: `1 + 2 ^ -23`, `-0`, `-3/2` and `1` exactly, and a layer with a NaN weight or
  an infinite bias does not decode.

`run` repeats the verdict checks on certificate files, through `CROWNNode.replayDiagnostic` and
`CROWNNode.check`. `check` decodes only the safety payload: the raised table in a file with no
`ibp` boxes and the phase `2` at the ReLU gets the verdict of the table, accepted with the true
claim and rejected with the false one, while `replayDiagnostic` rejects that trace.
-/

public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)
open TorchLean.Tensor
open TorchLean.CROWN
open Graph
open TorchLean.Certificate
open DecimalJson (Value)

namespace TorchLeanTest.Verification.CertificateVerdict
open TorchLean

/-! ## An artifact that agrees with the replay and fails the verdict -/

/-- The binary32 value with bit pattern `n`. -/
def word (n : Nat) : Binary 8 23 :=
  Binary.ofNatBits n

/-- The weight `a = 1 + 2 ^ -23`, the binary32 successor of `1`. -/
def weight : Binary 8 23 :=
  word 0x3F800001

/-- The layer `x ↦ a x` from one feature to one. -/
def layer : SomeLinear (Binary 8 23) :=
  ⟨1, 1, ⟨Tensor.full _ weight, Tensor.ofFn fun _ => word 0⟩⟩

/-- The graph `y = a relu (a x)` and its payload. -/
def net : Except String (IR.Graph × IR.Payload (Binary 8 23)) :=
  IR.Graph.mlp (fun n => ⟨_, _, Op.relu (s := [n])⟩) #[layer, layer]

/-- The graph of `net`. -/
def graph : IR.Graph :=
  match net with
  | .ok (G, _) => G
  | .error _ => ⟨#[], #[]⟩

/-- The payload of `net`. -/
def payload : IR.Payload (Binary 8 23) :=
  match net with
  | .ok (_, P) => P
  | .error _ => {}

/-- The input box `1 ≤ x ≤ 2`. -/
def box : FlatBox (Binary 8 23) :=
  ⟨1, Tensor.ofFn fun _ => word 0x3F800000, Tensor.ofFn fun _ => word 0x40000000⟩

/-- Lean's IBP trace of `G` on `box`. -/
def ibp : Array (Option (FlatBox (Binary 8 23))) :=
  Op.runIBP graph payload (Op.inputSeeds graph [box])

/-- The certificate with no affine entries or α vectors. -/
def bare : CROWNNode :=
  { ctx := ⟨0, 1⟩, crown := #[], alpha := Array.replicate graph.nodes.size none }

/-- The trace with Lean's boxes and no phases. -/
def trace : CROWNNode.Trace := { ibp := ibp }

/-- The replay's table: each entry is the replay of the entries before it. -/
def replayed : CROWNNode :=
  { bare with
    crown := Op.tabulate (CROWNNode.replayStep graph payload ibp bare trace) graph.nodes.size }

/-- The output node. -/
def outputId : Nat := 7

/-- The table of `replayed` with the upper weight `1 + 3 * 2 ^ -23` at node `id`. -/
def raisedAt (id : Nat) : CROWNNode :=
  { replayed with crown := replayed.crown.modify id fun entry => entry.map fun e =>
      { e with affine.hi.weight := Tensor.full _ (word 0x3F800003) } }

/-- The table raised at the output, whose upper weight `1 + 3 * 2 ^ -23` is at least
`a a = 1 + 2 ^ -22 + 2 ^ -46`. -/
def raised : CROWNNode := raisedAt outputId

/-- The claim `y + c ≤ 0` at the output, with `c` the binary32 value with bit pattern `bits`. -/
def claim (bits : Nat) : FiniteArtifact.Query :=
  { outputId := outputId, strict := false,
    inequalities :=
      ⟨1, 1, ⟨Tensor.full _ (word 0x3F800000), Tensor.ofFn fun _ => word bits⟩⟩ }

/-- The true claim `y ≤ 3`. -/
def claimTrue : FiniteArtifact.Query := claim 0xC0400000

/-- The false claim `y ≤ 2 + 2 ^ -21`: at `x = 2`, `y = 2 a a = 2 + 2 ^ -21 + 2 ^ -45`. -/
def claimFalse : FiniteArtifact.Query := claim 0xC0000002

-- The output is the last of the eight nodes, and the ReLU is stable on the box.
#guard graph.nodes.size = 8 && graph.outputs == #[⟨outputId, 0⟩]
#guard (ibp[3]?).join.any fun B => B.dim == 1 &&
  (List.finRange B.dim).all fun i => (Binary.toRat? (B.box.lo.getScalar i)).any (0 < ·)

-- The claim `y ≤ 2 + 2 ^ -21` is false at `x = 2`, in exact arithmetic.
#guard (Binary.toRat? weight).any fun q => decide (2 + 1 / 2 ^ 21 < 2 * (q * q))

-- The replay's upper form at the output is `(1 + 2 ^ -22) x + 0`.
#guard (replayed.crown[outputId]?).join.any fun e =>
  (List.finRange e.outDim).all fun i => (List.finRange e.inDim).all fun j =>
    (Tensor.get2 e.affine.hi.weight i j).toNatBits == 0x3F800002 &&
      (e.affine.hi.bias.getScalar i).toNatBits == 0

/-- The node diagnostics of `cert` against the replay. -/
def mismatches (cert : CROWNNode) : Array String :=
  CROWNNode.mismatches graph ibp cert trace (CROWNNode.replayStep graph payload ibp cert trace)

-- The replay's table agrees with the replay at every node.
#guard (mismatches replayed).isEmpty && CROWNNode.replayAgrees replayed trace graph payload ibp

-- Its upper form passes the margin of the false claim, its output entry does not dominate the
-- exact transfer, and the verdict rejects it with either claim.
#guard match FiniteArtifact.decode graph payload box replayed claimFalse with
  | none => false
  | some d =>
      d.output.check d.artifact.bounds d.graph.input && !d.artifact.check d.graph.input
#guard !(CROWNNode.verdict graph payload box replayed claimFalse).isAccepted
#guard !(CROWNNode.verdict graph payload box replayed claimTrue).isAccepted

-- The raised table differs from the replay at the output only, and the verdict accepts it with the
-- true claim and rejects it with the false one.
#guard (mismatches raised).size == 1 &&
    !CROWNNode.replayAgrees raised trace graph payload ibp
#guard (CROWNNode.verdict graph payload box raised claimTrue).claim? == some .exactRealSafety
#guard !(CROWNNode.verdict graph payload box raised claimFalse).isAccepted

/-- The table raised at the first layer, node `3`, with the ReLU's entry the replay of the raised
one. -/
def raisedChain : CROWNNode :=
  let cert := raisedAt 3
  let relu := CROWNNode.replayStep graph payload ibp cert trace cert.crown 4
  { cert with crown := cert.crown.set! 4 relu }

-- Each entry is compared with Lean's own table, so the ReLU's entry, consistent with the raised
-- entry it reads, is reported with it, and the output, which is Lean's, is not.
#guard ((mismatches raisedChain).map fun msg => (msg.splitOn "\n").head!) ==
  #["[CROWNNode] mismatch at node 3", "[CROWNNode] mismatch at node 4"]

/-! ## The decoder follows references, not the node order -/

/-- For each node of `shuffled`, the node of `graph` it copies. -/
def shuffledFrom : List Nat := [6, 0, 2, 1, 3, 4, 5, 7, 7]

/-- The node at `id` of `graph`, an operator reading `refs`. -/
def nodeAt (id : Nat) (refs : Array IR.Ref := #[]) : IR.Node :=
  match graph.nodes[id]? with
  | some (.op o _) => .op o refs
  | some node => node
  | none => .const (.value [])

/-- The nodes of `graph` with the weight and the bias of each layer swapped, the second layer's
bias first, the input second, and a ReLU of the output last. -/
def shuffled : IR.Graph :=
  ⟨#[nodeAt 6, nodeAt 0, nodeAt 2, nodeAt 1, nodeAt 3 #[⟨3, 0⟩, ⟨2, 0⟩, ⟨1, 0⟩], nodeAt 4 #[⟨4, 0⟩],
    nodeAt 5, nodeAt 7 #[⟨6, 0⟩, ⟨0, 0⟩, ⟨5, 0⟩], nodeAt 4 #[⟨7, 0⟩]], #[⟨outputId, 0⟩]⟩

/-- The constants of `payload` at the nodes of `shuffled`. -/
def shuffledPayload : IR.Payload (Binary 8 23) :=
  { const? := fun id => shuffledFrom[id]?.bind payload.const? }

/-- The entries of `cert` at the nodes of `shuffled`, with no entry at the last ReLU. -/
def shuffle (cert : CROWNNode) : CROWNNode :=
  { ctx := ⟨1, 1⟩,
    crown := ((shuffledFrom.take 8).map fun id => (cert.crown[id]?).join).toArray.push none,
    alpha := (shuffledFrom.map fun id => (cert.alpha[id]?).join).toArray }

-- The shuffled graph passes `Graph.check`, the output is not its last node, and it decodes with
-- the input at node `1` and the output at node `7`.
#guard (shuffled.check matches .ok ()) && shuffled.nodes.size == 9
#guard (FiniteArtifact.decodeGraph shuffled shuffledPayload box).any fun g =>
  g.program.inputId == 1 && g.program.id == outputId
-- Its verdicts are those of `graph`: the raised table proves the true claim and not the false one,
-- and the replay's table is rejected.
#guard (CROWNNode.verdict shuffled shuffledPayload box (shuffle raised) claimTrue).claim? ==
  some .exactRealSafety
#guard !(CROWNNode.verdict shuffled shuffledPayload box (shuffle raised) claimFalse).isAccepted
#guard !(CROWNNode.verdict shuffled shuffledPayload box (shuffle replayed) claimTrue).isAccepted

/-! ## Coefficient decoding -/

/-- The layer from one feature to two whose weights have the bit patterns `a` and `b` and whose
biases have the bit patterns `c` and `d`. -/
def coefficients (a b c d : Nat) : Linear (Binary 8 23) 1 2 :=
  ⟨Tensor.ofCoordFn fun (i, _, _) => word (if i.val = 0 then a else b),
    Tensor.ofFn fun i => word (if i.val = 0 then c else d)⟩

/-- The weights and biases of `decodeAffine` on the layer of `a`, `b`, `c` and `d`, and the same
read by `Binary.toRat?` at every stored entry. -/
def decodings (a b c d : Nat) : Option (Array ℚ × Array ℚ) × Option (Array ℚ × Array ℚ) :=
  let l := coefficients a b c d
  ((FiniteArtifact.decodeAffine l).map fun q => (q.weight.toArray, q.bias.toArray),
    do pure (← l.weight.toArray.mapM Binary.toRat?, ← l.bias.toArray.mapM Binary.toRat?))

#guard decodings 0x3F800001 0x80000000 0xBFC00000 0x3F800000 ==
  (some (#[1 + 1 / 2 ^ 23, 0], #[-3 / 2, 1]), some (#[1 + 1 / 2 ^ 23, 0], #[-3 / 2, 1]))
-- A NaN weight or an infinite bias has no rational value, so the layer does not decode.
#guard decodings 0x3F800001 0x7FC00000 0xBFC00000 0x3F800000 == (none, none)
#guard decodings 0x3F800001 0x80000000 0xBFC00000 0x7F800000 == (none, none)

/-- The JSON number of `n`. -/
def natJson (n : Nat) : Value :=
  .num { negative := false, significand := n, exponent := 0 }

/-- The trace fields of `trace`: Lean's boxes and no phases. -/
def traceFields : Array (String × Value) :=
  #[("ibp", .arr (trace.ibp.map fun B => (B.map NodeReplay.flatBoxToJson).getD .null))]

/-- Trace fields without `ibp` and with the phase `2` at the ReLU node, which `Trace.parse`
rejects. -/
def brokenTrace : Array (String × Value) :=
  #[("phases", .arr (Array.ofFn (n := graph.nodes.size) fun i =>
    if i.val = 3 then .arr #[natJson 2] else .null))]

/-- The JSON text of `cert` without α vectors, with the trace fields `traceFields`, `none` when an
affine entry has no JSON form. -/
def certText (cert : CROWNNode) (traceFields : Array (String × Value)) : Option String := do
  let crown ← cert.crown.mapM fun
    | none => some Value.null
    | some e => NodeReplay.affineBoundsToJson? e
  pure <| Value.render <| .obj <|
    #[("ctx", .obj #[("inputId", natJson cert.ctx.inputId),
        ("inputDim", natJson cert.ctx.inputDim)])] ++
      traceFields ++ #[("crown", .arr crown)]

/-- The replay diagnostic, or the reader's error, and the verdict with `query` of `cert` written to
a file with the trace fields `traceFields`. -/
def onFile (cert : CROWNNode) (traceFields : Array (String × Value))
    (query : FiniteArtifact.Query) : IO (Except IO.Error (Array String) × Report) := do
  let some text := certText cert traceFields
    | throw <| IO.userError "certificate verdict: an affine entry has no JSON form"
  IO.FS.withTempFile fun handle path => do
    handle.putStr text
    handle.flush
    let diagnostic ← (CROWNNode.replayDiagnostic graph payload [box] path.toString).toBaseIO
    let report ← CROWNNode.check graph payload box query path.toString
    pure (diagnostic, report)

/-- On certificate files: the replay's table agrees with the replay and the verdict rejects it,
and the raised table differs from the replay and the verdict accepts it with the true claim. The
raised table without `ibp` boxes and with a malformed phase gets the verdict of the table, with
either claim, while the replay diagnostic rejects its trace. -/
def run : IO Unit := do
  let (agreeing, rejected) ← onFile replayed traceFields claimTrue
  let (differing, accepted) ← onFile raised traceFields claimTrue
  let (untraced, untracedTrue) ← onFile raised brokenTrace claimTrue
  let (_, untracedFalse) ← onFile raised brokenTrace claimFalse
  for (ok, msg) in [(agreeing.toOption.any (·.isEmpty),
        "the replay diagnostic reported the replay's table"),
      (!rejected.isAccepted, "the verdict accepted the replay's table"),
      (differing.toOption.any (·.size == 1),
        "the replay diagnostic did not report the raised table once"),
      (accepted.isAccepted, "the verdict rejected the raised table"),
      (untraced.toOption.isNone, "the replay diagnostic read a malformed trace"),
      (untracedTrue.claim? == (CROWNNode.verdict graph payload box raised claimTrue).claim? &&
          untracedTrue.isAccepted,
        "the verdict on the raised table without its trace differs from the table's"),
      (!untracedFalse.isAccepted, "the verdict without the trace accepted the false claim")] do
    unless ok do
      throw <| IO.userError s!"certificate verdict: {msg}"
  IO.println "  CROWN node verdict: replay diagnostic and verdict tests passed"

end TorchLeanTest.Verification.CertificateVerdict

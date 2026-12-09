/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Affine
public import TorchLean.NN.IR.Graph
public import TorchLean.Verify.Certificate.DecimalJSON
public import TorchLean.Verify.DecimalRounding
public import TorchLean.Verify.Certificate.DecimalJSONRoundTrip -- shake: keep
public import TorchLean.Verify.Tensor

/-!
# Node-Certificate Replay

Parsing, exact comparison, and local replay for node-wise verification certificates.

The IBP and CROWN checkers consume the same basic artifact shapes: flat interval boxes, affine
lower/upper bounds, and optional per-node vectors. Those format-level operations live here so each
checker can focus on its propagation rule. `IBPNode.check` checks interval propagation.
`CROWNNode.replayDiagnostic` compares affine entries with Lean's binary32 α-CROWN replay, with
optional ReLU phases, and `CROWNNode.check` decides a certificate by the exact rational checks of
`FiniteArtifact.isAccepted`.

The JSON artifact is always untrusted. The helpers here only parse and compare data.
`IBPNode.check` and `CROWNNode.replayDiagnostic` recompute each bound inside Lean and compare it
with the artifact. Numbers are read as exact signed decimals (`TorchLean.Certificate.DecimalJson`),
so `-0.0` is the negative zero.

Each box endpoint and affine coefficient stands for its rounded binary32 value. The decimal is
converted once by FloatLib's `Model.convertDecimalText`, as in IEEE 754-2019 section 5.12, outward
for an interval endpoint and to nearest for a coefficient, and it overflows as section 7.4 says for
that rounding direction. To nearest, a magnitude of at least `2 ^ 128 - 2 ^ 103`, halfway between
the largest finite value and `2 ^ 128`, is the infinity of its sign, and a smaller one is finite. So
`1e39` is `+∞` as an upper endpoint or a coefficient and the largest finite value as a lower
endpoint, and `-1e39` symmetrically. An α entry is rounded to nearest after its decimal is checked
to lie in `[0, 1]`, and the integers of `ctx` and of the phases are read exactly.

Interval claims are compared by containment, and an affine transcript agrees with the replay
only when it equals the executable binary32 result bit for bit. A matrix entry must be finite. An
offset may be the infinity that bounds nothing on its side, `-∞` in `loC` and `+∞` in `hiC`, but
not the other infinity. The writers `flatBoxToJson` and `affineBoundsToJson?` emit each finite
binary32 value as its exact decimal, which these readers round back to the same value, and an
infinity as `±1e39`.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)


namespace TorchLean.Certificate.NodeReplay

open CROWN
open Graph
open DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)
open TorchLean.Tensor

/--
Whether `outer` contains `inner` componentwise, and `false` for boxes of different dimensions.

The comparison has no tolerance after decimal decoding. The decoded lower endpoint may lie farther
down and the upper endpoint farther up, but neither may lie inward of the recomputed box.
-/
def flatBoxContains {α : Type} [Storage α] [Context α] (outer inner : FlatBox α) : Bool :=
  if h : outer.dim = inner.dim then
    Verification.boxContains outer.box.lo outer.box.hi (Tensor.castDim h.symm inner.box.lo)
      (Tensor.castDim h.symm inner.box.hi)
  else
    false

/-!
## Proved replay

`replayReports` calls `report` at each of the `size` nodes, in node order, on the supplied entry
and on the step's entry at that node. If `report` is silent only when the two are equal, an empty
result means that every supplied entry equals the step's entry (`replayReports_spec`), and
`replayAccepts` also requires one supplied entry per node (`replayAccepts_spec`). When the step
replays each node from the supplied entries, this is local consistency. `CROWNNode.mismatches` is
this traversal with the IBP containment, parent, dimension and bitwise checks of a node, and with a
step that reads Lean's own table (`CROWN.Op.tabulate`), whose entries are computed from Lean's
entries of the earlier nodes, never from the supplied ones. So a wrong entry is reported at its
node, and so is an entry computed from a wrong parent. A replay from the supplied entries would
report the error at a later node instead: in a chain of a linear layer, a ReLU and a linear layer
whose first entry is raised and whose ReLU entry is replayed from it, that step accepts the wrong
ReLU entry and reports the output, whose entry is Lean's. `CROWNNode.replayAgrees` is
`replayAccepts` with those checks. In binary32 the α-CROWN replay rounds to nearest, and an entry
equal to its replay need not enclose its node's value. So agreement with the replay is a diagnostic,
not a safety verdict. Over `ℝ`, `TorchLean.CROWN.Op.Alpha.encloses_of_run` proves enclosure for a
table whose entries `alphaStep?` replays.
-/

/--
The reports of `report` over the `size` nodes, in node order: at node `i`, `report i e r` on the
supplied entry `e = entries.getD i none`, `none` past the end of `entries`, and its replay
`r = step entries i`.
-/
def replayReports {β ρ : Type} (size : Nat) (step : Array (Option β) → Nat → Option β)
    (entries : Array (Option β)) (report : Nat → Option β → Option β → List ρ) : List ρ :=
  (List.range size).flatMap fun i => report i (entries.getD i none) (step entries i)

/-- If `report` returns no finding only when the supplied entry equals its replay (`faithful`), an
empty result means that `entries[id]! = step entries id` for every `id < size`. -/
theorem replayReports_spec {β ρ : Type} (size : Nat) (step : Array (Option β) → Nat → Option β)
    (entries : Array (Option β)) (report : Nat → Option β → Option β → List ρ)
    (faithful : ∀ i e r, report i e r = [] → e = r)
    (hempty : replayReports size step entries report = []) :
    ∀ id : Nat, id < size → entries[id]! = step entries id := fun id hid => by
  have h := faithful id _ _ (List.flatMap_eq_nil_iff.mp hempty id (List.mem_range.mpr hid))
  rw [Array.getD_eq_getD_getElem?] at h
  rw [getElem!_def, ← h]
  cases entries[id]? <;> rfl

/-- Whether the supplied table `entries` has one entry for each of the `size` nodes and
`replayReports` reports nothing. -/
def replayAccepts {β ρ : Type} (size : Nat) (step : Array (Option β) → Nat → Option β)
    (entries : Array (Option β)) (report : Nat → Option β → Option β → List ρ) : Bool :=
  entries.size == size && (replayReports size step entries report).isEmpty

/-- If `report` returns no finding only when the supplied entry equals its replay (`faithful`), a
table that `replayAccepts` accepts has `size` entries, and each entry equals its replay. -/
theorem replayAccepts_spec {β ρ : Type} (size : Nat) (step : Array (Option β) → Nat → Option β)
    (entries : Array (Option β)) (report : Nat → Option β → Option β → List ρ)
    (faithful : ∀ i e r, report i e r = [] → e = r)
    (haccept : replayAccepts size step entries report = true) :
    entries.size = size ∧ ∀ id : Nat, id < size → entries[id]! = step entries id := by
  simp only [replayAccepts, Bool.and_eq_true, beq_iff_eq, List.isEmpty_iff] at haccept
  exact ⟨haccept.1, replayReports_spec size step entries report faithful haccept.2⟩

/-- The decimals of a length-`dim` JSON vector, with `ctx` naming the vector in the error. -/
def decimalVec (ctx : String) (dim : Nat) (v : Value) : IO (Fin dim → Decimal) := do
  let some ds := v.decimals? dim
    | throw <| IO.userError s!"Invalid {ctx}: expected numeric array length {dim}"
  pure ds

/-- The decimals of a `rows × cols` JSON matrix, with `ctx` naming the matrix in the error. -/
def decimalMatrix (ctx : String) (rows cols : Nat) (v : Value) :
    IO (Fin rows → Fin cols → Decimal) := do
  let err := IO.userError s!"Invalid {ctx}: expected numeric matrix {rows}x{cols}"
  let .arr xs := v | throw err
  let some parsed := xs.mapM (Value.decimals? cols) | throw err
  if h : parsed.size = rows then
    pure fun i => parsed[i.val]'(by rw [h]; exact i.isLt)
  else
    throw err

/-- A binary32 vector of decimals, each rounded once with `mode`. -/
def binary32Vec (mode : Model.IEEERoundingMode) (dim : Nat) (ds : Fin dim → Decimal) :
    Tensor (ExecFloat.Binary 8 23) [dim] :=
  Tensor.ofFn fun i =>
    ExecFloat.Binary.ofModel (Model.convertDecimalText .binary32 mode (ds i)).value

/-- A binary32 matrix of decimals, each rounded once to nearest. -/
def binary32Matrix (rows cols : Nat) (ds : Fin rows → Fin cols → Decimal) :
    Tensor (ExecFloat.Binary 8 23) [rows, cols] :=
  Tensor.ofCoordFn fun (i, k, _) =>
    ExecFloat.Binary.ofModel (Model.convertDecimalText .binary32 .nearest (ds i k)).value

/--
Parse a flat interval box `{"lo": [...], "hi": [...]}` from JSON, with `null` for no box.

Each endpoint is an exact decimal, each lower one at most its upper one, rounded once into binary32:
lower endpoints toward `-∞` and upper endpoints toward `+∞`. The parsed box is therefore the
smallest binary32 box containing the decimal box the artifact states. A decimal beyond the binary32
range rounds outward, so `1e39` is `+∞` as an upper endpoint and the largest finite value as a
lower one, and `-1e39` symmetrically. Containment is then checked exactly on binary32 values, and a
decimal endpoint that lies inward of Lean's endpoint by less than one binary32 ulp is read as
Lean's value. A serialization that prints each endpoint as its shortest round-trip decimal passes
the check.
-/
def parseFlatBox? (dim : Nat) (v : Value) : IO (Option (FlatBox (ExecFloat.Binary 8 23))) := do
  match v with
  | .null => pure none
  | _ =>
      let lo ← decimalVec "ibp[i].lo" dim (← IO.ofExcept (v.field "lo" "ibp[i]"))
      let hi ← decimalVec "ibp[i].hi" dim (← IO.ofExcept (v.field "hi" "ibp[i]"))
      unless (List.finRange dim).all fun i => DecimalJson.Decimal.isLE (lo i) (hi i) do
        throw <| IO.userError "Invalid ibp[i]: every lower bound must be <= its upper bound"
      pure (some ⟨dim, binary32Vec .down dim lo, binary32Vec .up dim hi⟩)

/--
Parse an optional α vector for α-CROWN ReLU relaxations, with `null` for no vector.

The replay gives no bound at a ReLU whose slopes leave `[0, 1]` (`ReLU.slopes?`). The parser
checks that range on the exact decimals at the JSON boundary, so it names the entry of a certificate
whose α leaves the range, even an entry such as `1.00000001` that rounds into it. Each entry is then
rounded once to the nearest binary32 value. Rounding is monotone and `0` and `1` are exact, so the
range survives the conversion.
-/
def parseAlphaVec? (dim : Nat) (v : Value) (ctx : String := "alpha[i]") :
    IO (Option (FlatTensor (ExecFloat.Binary 8 23))) := do
  match v with
  | .null => pure none
  | _ =>
      let a ← decimalVec ctx dim v
      let zero : Decimal := { negative := false, significand := 0, exponent := 0 }
      let one : Decimal := { negative := false, significand := 1, exponent := 0 }
      for k in List.finRange dim do
        unless DecimalJson.Decimal.isLE zero (a k) && DecimalJson.Decimal.isLE (a k) one do
          let got := DecimalJson.Decimal.render (a k)
          throw <| IO.userError
            s!"Invalid {ctx}[{k.val}]: α-CROWN requires 0 ≤ alpha ≤ 1, got {got}"
      pure (some ⟨dim, binary32Vec .nearest dim a⟩)

/-- The bits of the binary32 infinity that bounds nothing on the side of an affine offset: `+∞` for
an upper bound (`upper`) and `-∞` for a lower one. -/
def vacuousOffsetBits (upper : Bool) : Nat :=
  if upper then 0x7F800000 else 0xFF800000

/-- Whether a binary32 affine form `x ↦ W x + b` of an upper bound (`upper`) or a lower one has
finite matrix entries and offsets that are finite or the infinity `vacuousOffsetBits upper`. -/
def isValidAffineForm {n m : Nat} (upper : Bool) (a : Linear (ExecFloat.Binary 8 23) n m) :
    Bool :=
  (List.finRange m).all fun i =>
    ((a.bias.getScalar i).isFinite || (a.bias.getScalar i).toNatBits == vacuousOffsetBits upper) &&
      (List.finRange n).all fun j => (Tensor.get2 a.weight i j).isFinite

/--
Parse flattened affine bounds `{"loA": [[...]], "loC": [...], "hiA": [[...]], "hiC": [...]}` from
JSON, with `null` for no bound.

The replay diagnostic compares the affine transcript with Lean's binary32 replay bit for bit, so
each exact decimal coefficient is read as the binary32 value nearest to it, with a single rounding
that keeps the sign of a zero. A matrix entry whose binary32 value is not finite is rejected. An
offset may be the infinity that bounds nothing on its side, `-∞` in `loC` and `+∞` in `hiC` (written
`-1e39` and `1e39`, as by `endpointToJson`), and an offset rounding to the other infinity is
rejected.
-/
def parseAffineBounds? (inDim outDim : Nat) (v : Value) :
    IO (Option (FlatAffineBounds (ExecFloat.Binary 8 23))) := do
  match v with
  | .null => pure none
  | _ =>
      let field (k : String) : IO Value := IO.ofExcept (v.field k "crown[i]")
      let loA ← decimalMatrix "crown[i].loA" outDim inDim (← field "loA")
      let loC ← decimalVec "crown[i].loC" outDim (← field "loC")
      let hiA ← decimalMatrix "crown[i].hiA" outDim inDim (← field "hiA")
      let hiC ← decimalVec "crown[i].hiC" outDim (← field "hiC")
      let loAff : Linear (ExecFloat.Binary 8 23) inDim outDim :=
        { weight := binary32Matrix outDim inDim loA, bias := binary32Vec .nearest outDim loC }
      let hiAff : Linear (ExecFloat.Binary 8 23) inDim outDim :=
        { weight := binary32Matrix outDim inDim hiA, bias := binary32Vec .nearest outDim hiC }
      unless isValidAffineForm false loAff && isValidAffineForm true hiAff do
        throw <| IO.userError
          "Invalid crown[i]: an affine coefficient overflows binary32 (only loC to -∞, hiC to +∞)"
      pure (some { inDim := inDim, outDim := outDim, affine.lo := loAff, affine.hi := hiAff })

/--
Parse one JSON entry per graph node, where `dims` holds the flattened output size of each node. The
array must have exactly `dims.size` entries, and each entry is parsed with its node's output size.
-/
def parsePerNode {β : Type} (dims : Array Nat) (label : String) (arr : Array Value)
    (parse : Nat → Value → IO β) : IO (Array β) := do
  unless arr.size = dims.size do
    throw <| IO.userError s!"{label} length {arr.size} ≠ node count {dims.size}"
  (dims.zip arr).mapM fun (dim, entry) => parse dim entry

/-- The flattened size of output `0` of a node of a graph of registered operators, which is the
length of its certificate entries, and `0` for a node without outputs. -/
def outputSize (n : IR.Node) : Nat :=
  (n.outs.head?.map (·.shape.size)).getD 0

end TorchLean.Certificate.NodeReplay

namespace TorchLean.Certificate
open TorchLean.CROWN
open TorchLean.CROWN.Graph
open TorchLean.Certificate.DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)

/--
A node-wise CROWN certificate, the payload of the safety verdict: the affine context, the affine
bounds per node and the optional α vectors of the ReLU lower relaxations. `CROWNNode.check` decodes
only these, and the replay diagnostic reads them with its trace `CROWNNode.Trace`.
-/
structure CROWNNode where
  /-- Affine-propagation context, including the chosen input node and flattened input dimension. -/
  ctx : AffineContext
  /-- Optional per-node affine lower/upper bounds. -/
  crown : Array (Option (FlatAffineBounds (ExecFloat.Binary 8 23)))
  /-- Optional per-node α values for ReLU lower relaxations. -/
  alpha : Array (Option (FlatTensor (ExecFloat.Binary 8 23)))

/--
The trace of a CROWN node certificate that only `CROWNNode.replayDiagnostic` reads: the interval
box per node and the optional ReLU phases. The safety verdict `CROWNNode.check` neither reads nor
requires it.
-/
structure CROWNNode.Trace where
  /-- Per-node interval boxes, `null` at a node without a scalar output.
  `CROWNNode.replayDiagnostic` reports each box that does not contain Lean's recomputed box, and
  its replay reads Lean's boxes. -/
  ibp : Array (Option (FlatBox (ExecFloat.Binary 8 23)))
  /-- Optional per-node ReLU phases, written `-1` inactive, `0` unconstrained, `1` active in the
  certificate (`NodeReplay.parsePhases?`). A phase must be one that Lean's IBP interval already
  proves, or the replay gives the node no bound and `CROWNNode.replayDiagnostic` reports it. -/
  phases : Array (Option (Array CROWN.ReLU.Phase)) := #[]

end TorchLean.Certificate

namespace TorchLean.Certificate.NodeReplay
open CROWN
open Graph
open DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)
open TorchLean.Tensor

/-- One node's ReLU phases from JSON: `null`, or `dim` integers each `-1`, `0` or `1`, decoded by
`ReLU.Phase.ofInt?`. -/
def parsePhases? (dim : Nat) (v : Value) : IO (Option (Array ReLU.Phase)) := do
  match v with
  | .null => pure none
  | .arr xs =>
      unless xs.size = dim do
        throw <| IO.userError s!"Invalid phases[i]: expected int array length {dim}"
      let mut out : Array ReLU.Phase := Array.mkEmpty dim
      for h : k in [0:xs.size] do
        let some i := xs[k].int?
          | throw <| IO.userError s!"Invalid phases[i][{k}]: expected int"
        let some ph := ReLU.Phase.ofInt? i
          | throw <| IO.userError s!"Invalid phases[i][{k}]: expected -1/0/1"
        out := out.push ph
      pure (some out)
  | _ => throw <| IO.userError "Invalid phases[i]: expected null or int array"

end TorchLean.Certificate.NodeReplay

namespace TorchLean.Certificate.CROWNNode
open TorchLean.Certificate.NodeReplay
open TorchLean.CROWN.Graph
open TorchLean.Certificate.DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)

/--
Parse the safety payload of a CROWN node certificate for a graph whose nodes have the flattened
output sizes `dims`: `ctx`, `crown` and the optional `alpha`. The trace fields `ibp` and `phases`
are not read (`Trace.parse`).

The producer may omit `"alpha"`, and then no node has a custom α vector. Whenever α is present,
`parseAlphaVec?` enforces the `[0,1]` side condition of the ReLU relaxation proof.
-/
def parse (dims : Array Nat) (top : Value) :
    IO CROWNNode := do
  let ctxV ← IO.ofExcept <| top.field "ctx" "top-level"
  let inputId ← IO.ofExcept <| ctxV.field "inputId" "ctx" >>= (·.nat "ctx.inputId")
  let inputDim ← IO.ofExcept <| ctxV.field "inputDim" "ctx" >>= (·.nat "ctx.inputDim")
  let ctx : CROWN.AffineContext := { inputId := inputId, inputDim := inputDim }

  let crownArr ← IO.ofExcept <| top.field "crown" "top-level" >>= (·.array "top-level.crown")
  let alphaArr ←
    match ← IO.ofExcept (top.field? "alpha" "top-level") with
    | none => pure (Array.replicate dims.size Value.null)
    | some alphaV => IO.ofExcept (alphaV.array "top-level.alpha")

  let crown ← parsePerNode dims "crown" crownArr (parseAffineBounds? ctx.inputDim)
  let alpha ← parsePerNode dims "alpha" alphaArr fun dim entry => parseAlphaVec? dim entry
  pure { ctx, crown, alpha }

/--
Parse the trace of a CROWN node certificate for a graph whose nodes have the flattened output sizes
`dims`: the `ibp` boxes and the optional `phases`. The producer may omit `"phases"`, and then no
node has a phase.
-/
def Trace.parse (dims : Array Nat) (top : Value) : IO Trace := do
  let ibpArr ← IO.ofExcept <| top.field "ibp" "top-level" >>= (·.array "top-level.ibp")
  let ibp ← parsePerNode dims "ibp" ibpArr parseFlatBox?
  let phasesArr ←
    match ← IO.ofExcept (top.field? "phases" "top-level") with
    | none => pure (Array.replicate dims.size Value.null)
    | some phasesV => IO.ofExcept (phasesV.array "top-level.phases")
  let phases ← parsePerNode dims "phases" phasesArr parsePhases?
  pure { ibp, phases }

end TorchLean.Certificate.CROWNNode

namespace TorchLean.Certificate.NodeReplay
open CROWN
open Graph
open DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)
open TorchLean.Tensor

/-! ## Writing certificate entries -/

/-- A box endpoint as a JSON number: its exact decimal with the sign of zero, `1e39` for `+∞` and
`-1e39` for `-∞`, and `null` for NaN, which `parseFlatBox?` rejects. -/
def endpointToJson (x : ExecFloat.Binary 8 23) : Value :=
  match DecimalJson.Decimal.ofBinary32? x with
  | some d => .num d
  | none =>
      if decide (0 < x) then .num { negative := false, significand := 1, exponent := 39 }
      else if decide (x < 0) then .num { negative := true, significand := 1, exponent := 39 }
      else .null

/-- A flat interval box as the JSON object `{"lo": [...], "hi": [...]}` of its endpoints. Reading
it with `parseFlatBox?` rounds `±1e39` outward, so the box read contains the box written. -/
def flatBoxToJson (B : FlatBox (ExecFloat.Binary 8 23)) : Value :=
  .obj #[("lo", .arr (Array.ofFn fun i => endpointToJson (B.box.lo.getScalar i))),
    ("hi", .arr (Array.ofFn fun i => endpointToJson (B.box.hi.getScalar i)))]

/-- A binary32 coefficient as its exact decimal JSON number, the negative zero as `-0.0`. Only
finite values are written, so an infinity or NaN gives `none`. -/
def coefficientToJson? (x : ExecFloat.Binary 8 23) : Option Value :=
  (DecimalJson.Decimal.ofBinary32? x).map .num

/-- An offset of an upper bound (`upper`) or a lower one as a JSON number: its exact decimal, or
`endpointToJson` of the infinity `vacuousOffsetBits upper`, and `none` for the other infinity and
NaN. -/
def offsetToJson? (upper : Bool) (x : ExecFloat.Binary 8 23) : Option Value :=
  match DecimalJson.Decimal.ofBinary32? x with
  | some d => some (.num d)
  | none => if x.toNatBits == vacuousOffsetBits upper then some (endpointToJson x) else none

/-- An affine form `x ↦ W x + b` of an upper bound (`upper`) or a lower one as the JSON values of
its matrix and its offset vector, or `none` unless `isValidAffineForm upper` holds. -/
def affineFormToJson? {n m : Nat} (upper : Bool) (a : Linear (ExecFloat.Binary 8 23) n m) :
    Option (Value × Value) := do
  let rows ← (Array.ofFn fun (i : Fin m) =>
    (Array.ofFn fun (j : Fin n) => coefficientToJson? (Tensor.get2 a.weight i j)).mapM id).mapM id
  let c ← (Array.ofFn fun i => offsetToJson? upper (a.bias.getScalar i)).mapM id
  pure (.arr (rows.map .arr), .arr c)

/-- Affine bounds as the JSON object `{"loA", "loC", "hiA", "hiC"}` that `parseAffineBounds?`
reads, or `none` when a matrix entry is not finite or an offset is NaN or the infinity on its
bounded side (`+∞` in `loC`, `-∞` in `hiC`). -/
def affineBoundsToJson? (B : FlatAffineBounds (ExecFloat.Binary 8 23)) : Option Value := do
  let (loA, loC) ← affineFormToJson? false B.affine.lo
  let (hiA, hiC) ← affineFormToJson? true B.affine.hi
  pure (.obj #[("loA", loA), ("loC", loC), ("hiA", hiA), ("hiC", hiC)])

/-- Pretty-printer for a flat box, used in certificate mismatch messages. -/
def prettyFlatBox {α : Type} [Storage α] [ToString α] (B : FlatBox α) : String :=
  s!"dim={B.dim}, lo={Tensor.pretty B.box.lo}, hi={Tensor.pretty B.box.hi}"

/-- Pretty-printer for affine bounds, used in certificate mismatch messages. -/
def prettyAffineBounds {α : Type} [Storage α] [ToString α]
    (B : FlatAffineBounds α) : String :=
  s!"inDim={B.inDim}, outDim={B.outDim}, " ++
    s!"loA={Tensor.pretty B.affine.lo.weight}, loC={Tensor.pretty B.affine.lo.bias}, " ++
    s!"hiA={Tensor.pretty B.affine.hi.weight}, hiC={Tensor.pretty B.affine.hi.bias}"

end TorchLean.Certificate.NodeReplay

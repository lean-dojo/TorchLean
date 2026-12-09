import VersoManual
import TorchLean.Verify.Certificate.AbCROWNLeaf
import TorchLean.Verify.Certificate.IBP
import TorchLean.Verify.Certificate.IBPNode
import TorchLean.Verify.Certificate.CROWNNode
-- The parse layer demonstrated below lives here rather than in the checker file.
import TorchLean.Verify.JSON
-- The interval pass exercised under "Recomputing Interval Bounds" needs the tensor literal
-- notation, the builder and evaluator of graphs of registered operators, and the interval pass
-- with its soundness theorem.
import TorchLean.Tensor.Literal
import TorchLean.NN.IR.Builder
import TorchLean.Verify.CROWN.Op.ExecCert
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The checkers quoted below sit in a handful of sibling namespaces under `TorchLean.Certificate`,
-- and Verso keeps displayed code narrow enough to read beside the text. Opening the namespaces
-- here lets each `#check` fit on one line, and the printed signatures use those open namespaces.
open TorchLean
open Certificate
open Numeric (isCloseAbs)
open Tensor
open TorchLean (Tensor)
open CROWN.FlatBox (parseEndpoints)
-- The box and threshold predicates the leaf checker uses.
open Verification
-- The leaf checker compares exact rationals, whose `Context` instance is scoped here.
open scoped RationalAlgebraic
-- The soundness theorem of the interval pass below prints its operator-graph names relative to
-- this namespace.
open CROWN.Op

-- One signature below prints wider than this file's 100-column limit, so its `leanOutput` block
-- asks for `whitespace := lax` and is wrapped in the source. The rendered page still shows the
-- message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: verification certificates, their representation, checkers and soundness. -/

#doc (Manual) "Verification Certificates" =>
%%%
tag := "certificates"
%%%

A certificate is a finite artifact recording evidence for a verification claim, read by a checker
that accepts or rejects it. Separating production from checking lets the producer use expensive
heuristics (branch and bound over subdomains, optimized relaxation parameters, bound computation on
a GPU) without putting them inside the trusted argument, provided that acceptance implies the
claimed property. This separation is the central idea of proof-carrying code
{Informal.citet necula1997}[]. A certificate format is described by four things: how it is
generated, what it represents, what its checker checks, and which theorem, if any, connects
acceptance to the property.

What a checker can establish depends on what the artifact records. A list of boxes and claimed
lower bounds permits consistency checks on those fields. Proving that the lower bounds enclose the
network requires the graph and a justification of the bound transfers, and proving a property over
the original input region also requires that the represented boxes cover it. A search history can be
much larger than the useful evidence: failed choices of relaxation parameters need not appear in a
certificate if a checker can justify the final bounds without them. The search can then change while
the meaning of acceptance stays fixed. A file that records only a claimed margin can't support the
checks of a file that also records the network, the intermediate bounds and a derivation of that
margin.

Branch and bound shows what a certificate has to account for. When one bound over the input region
is too loose to prove a positive margin, the verifier splits the region and bounds each piece. Some
pieces are easy (every ReLU has a fixed phase there), while others need more splits or a better
relaxation. The final evidence has to state what was established on each piece and show that the
pieces cover the original region.

# The Leaf Artifact

TorchLean doesn't vendor the α,β-CROWN repository {Informal.citep betacrown2021}[], and its core
Lean build doesn't need that Python environment. Fresh leaf artifacts come from external verifier
output and TorchLean's conversion helper. An instrumented verifier exposes the terminal subdomains
of a branch-and-bound run, and the helper converts them into a JSON *leaf artifact*. TorchLean
parses that JSON and checks inside Lean that every leaf box lies inside the declared root input
region, that every leaf satisfies the exported local prune test ($`\exists i,\;lb_i>threshold_i` in
the exported fields), that the document is internally consistent (dimensions, array lengths and
cross-references), and that the leaf boxes cover the root.

These checks concern the JSON artifact itself. The bound propagation that produced each `lb` belongs
to the external producer, and the leaf format has no recompute-and-compare path for it.

For the bundled leaf artifact, the data path is:

- α,β-CROWN performs branch and bound outside Lean
- the producer exports or exposes terminal leaf domains
- TorchLean's converter writes those domains in `abcrown_leaf_artifact_v0_1.json`
- TorchLean parses the JSON
- Lean checks the structural predicate for each leaf
- the checker accepts or rejects the artifact.

In this format, `verified` or `pruned` means that a represented leaf passes the producer's exported
local test. It doesn't mean that Lean has proved the neural-network property on the root box.

# Example: The Bundled Leaf Artifact

We bundle a sample artifact with one two-dimensional leaf. Its box equals the declared root, its
exported lower bound is `1.0` and its threshold is `0.0`.

```terminal
# Check the bundled artifact against the leaf format's
# structural predicates.
scripts/lake.sh exe verify -- abcrown-leaf
```

Lean reports:

```terminal +output
[artifact] Checked 1 leaves: ok=1, bad=0
[artifact] consistent: the leaves cover the root and every leaf clears its threshold.
[artifact] The lower bounds are the producer's claims; TorchLean did not recompute them.
```

The counts are of represented leaves: `ok=1` means that the one parsed leaf passed the containment
and witness checks, and `bad=0` that none failed them. There's no count of network nodes, because
this entry point doesn't read or evaluate a network.

A temporary copy whose threshold exceeds the exported lower bound shows what is checked:

```terminal
# Raise the threshold and keep the redundant margin
# consistent with that edit.
jq '.leaves[0].threshold=[2.0] | .leaves[0].witness_margin=-1.0' \
  TorchLeanExamples/Verification/AbCROWN/sample_abcrown_leaf_artifact_v0_1.json \
  > /tmp/torchlean_bad_leaf.json

scripts/lake.sh exe verify -- abcrown-leaf /tmp/torchlean_bad_leaf.json
```

This time the verify command exits unsuccessfully:

```terminal +output
[artifact] leaf 0 rejected: witness index 0 does not satisfy lb > threshold
[artifact] Checked 1 leaves: ok=0, bad=1
error: Artifact failed checks for 1 leaves
```

The edited JSON still parses, but its witness fails the prune inequality. Below we separate that
failure from two others: a leaf outside the root and an index beyond the bound vector.

A leaf is accepted when its box lies inside the root, its dimensions are coherent, and some exported
lower bound exceeds its threshold. An optional witness index restricts the comparison to that
coordinate, and an optional margin must come with a valid index and agree with its difference. The
prune test has the form

$$`\exists i,\qquad lb_i>threshold_i.`

We transcribe the bundled leaf from
{src "TorchLeanExamples/Verification/AbCROWN/sample_abcrown_leaf_artifact_v0_1.json"}[the sample
file] as exact rationals, the values the checker reads from its decimals. The leaf box equals the
root, so in this artifact the single leaf covers the whole region. The checker tests containment,
the threshold comparison and the recorded margin separately.

```lean (name := leafData)
-- The bundled leaf occupies the entire declared
-- two-dimensional root box.
def rootLo : Tensor ℚ [2] := [-1.0, -1.0]
def rootHi : Tensor ℚ [2] := [1.0, 1.0]

def leafLo : Tensor ℚ [2] := [-1.0, -1.0]
def leafHi : Tensor ℚ [2] := [1.0, 1.0]

-- These are the producer's bound and threshold for its one
-- property expression.
def leafLb : Tensor ℚ [1] := [1.0]
def leafThr : Tensor ℚ [1] := [0.0]
```

Nesting is `Box.isSubbox`, which compares equally shaped tensors coordinatewise. The JSON decoder
rejects length mismatches before constructing these tensors:

```lean (name := within)
-- Equal root and leaf endpoints satisfy coordinatewise
-- containment.
#eval CROWN.Box.isSubbox rootLo rootHi leafLo leafHi
```

```leanOutput within
true
```

The prune test is `isThresholdRefuted` at the witness index recorded in the artifact. With a witness
it checks that one coordinate and doesn't search for another that passes, so coordinate `3` can't
rescue a leaf whose witness is coordinate `0`:

```lean (name := prune)
-- The named witness is coordinate zero, where 1.0 is
-- strictly greater than 0.0.
#eval isThresholdRefuted leafLb leafThr (some 0)
```

```leanOutput prune
true
```

The last check is the bookkeeping field. `witness_margin` should equal $`lb_i-threshold_i`, and the
checker recomputes the difference and compares:

```lean (name := margin)
-- Recompute the producer's recorded difference at the
-- witness coordinate.
#eval isCloseAbs
  (leafLb.getScalar 0 - leafThr.getScalar 0) 1.0
```

```leanOutput margin
true
```

The prune comparison uses the order of the rationals without a tolerance, so it establishes a strict
inequality between the decimals in the file. For the redundant `witness_margin` field, `isCloseAbs`
checks at absolute tolerance `1 / 1000000`, which allows a small discrepancy between the producer's
printed subtraction and the checker's recomputation. Passing the margin check can't compensate for a
failed prune inequality.

The three checks concern different objects. The first is about the input region, the second
compares a bound with a threshold, and the third checks a redundant subtraction. The vectors also
live in different spaces: `leafLo` and `leafHi` have two coordinates because the input has dimension
two, while `leafLb` and `leafThr` have one because this artifact records one property expression. A
property coordinate need not be a raw output class. It may represent a linear combination of logits,
such as a class margin.

The tolerance accepts the first pair below and rejects the slightly wider second pair:

```lean (name := marginTol)
#eval (isCloseAbs (1.0 : ℚ) 1.000001,
  isCloseAbs (1.0 : ℚ) 1.0000011)
```

```leanOutput marginTol
(true, false)
```

The first difference equals the absolute tolerance, which `isCloseAbs` accepts, and the second
exceeds it. The comparison is absolute, not relative. The checker reads a margin as the exact
rational of its decimal, so a margin such as the string `"Infinity"` is rejected before any
comparison.

The tampered copy above raised the threshold to `2.0`:

```lean (name := tampered)
-- Keep the bound at 1.0 while moving its required threshold
-- to 2.0.
def tamperedThr : Tensor ℚ [1] := [2.0]

#eval isThresholdRefuted leafLb tamperedThr (some 0)
```

```leanOutput tampered
false
```

The `jq` edit also set `witness_margin` to `-1.0`, which keeps the bookkeeping field consistent
with the new threshold:

```lean (name := tamperedMargin)
-- A correct subtraction can coexist with a failed strict
-- prune inequality.
#eval isCloseAbs
  (leafLb.getScalar 0 - tamperedThr.getScalar 0) (-1.0)
```

```leanOutput tamperedMargin
true
```

So the rejection comes from the prune test alone: the fields are mutually consistent, and the
claimed positive witness fails.

Equality at the threshold fails too. The predicate is `lb_i > threshold_i`, so a stored bound of
zero against a zero threshold supplies no strict witness. The schema's tolerance belongs only to the
redundant `witness_margin` comparison. It doesn't relax the property threshold or let a slightly
negative bound count as positive, and a consumer that reused the bookkeeping tolerance for pruning
would be checking a different statement.

## Leaf Acceptance Predicates

For a parsed leaf with both witness fields, acceptance is the conjunction of the three checks:

```lean (name := verdicts)
def leafVerdict (lo hi : Tensor ℚ [2])
    (lb thr : Tensor ℚ [1])
    (idx : Nat) (margin : ℚ) : String :=
  let within := CROWN.Box.isSubbox rootLo rootHi lo hi
  let pruned := isThresholdRefuted lb thr (some idx)
  let bookkeeping :=
    if h : idx < 1 then
      isCloseAbs (lb.getScalar ⟨idx, h⟩ -
        thr.getScalar ⟨idx, h⟩) margin
    else false
  let ok := within && pruned && bookkeeping
  s!"within={within} pruned={pruned} " ++
    s!"margin={bookkeeping} accept={ok}"

#eval do
  -- the bundled leaf
  IO.println <| leafVerdict
    [-1.0, -1.0] [1.0, 1.0] [1.0] [0.0] 0 1.0
  -- threshold raised past the lower bound
  IO.println <| leafVerdict
    [-1.0, -1.0] [1.0, 1.0] [1.0] [2.0] 0 (-1.0)
  -- one corner pushed outside the root box
  IO.println <| leafVerdict
    [-1.0, -1.0] [1.5, 1.0] [1.0] [0.0] 0 1.0
  -- witness index past the end of both arrays
  IO.println <| leafVerdict
    [-1.0, -1.0] [1.0, 1.0] [1.0] [0.0] 3 1.0
```

```leanOutput verdicts (whitespace := lax)
within=true pruned=true margin=true accept=true
within=true pruned=false margin=true accept=false
within=false pruned=true margin=true accept=false
within=true pruned=false margin=false accept=false
```

The bundled leaf passes all three checks. Raising the threshold fails the prune test, and pushing a
corner to `1.5` fails containment while the prune test still passes. An out-of-range witness index
fails both the prune and margin checks, since neither can retrieve the named coordinate. All of
these verdicts concern fields of the artifact, and none connects a lower bound to the network's
outputs.

## Parsing

The checker reads the box endpoints with `parseEndpoints`, which checks their lengths and order, and
the bounds with `DecimalJson.Value.rats`, all as the exact rationals their decimals denote. A parse
failure names the field it could not accept:

```lean (name := parseLayer)
-- Build small JSON documents that isolate one parser
-- condition at a time.
def leafText (lo hi lb : String) : String :=
  "{\"lo\": " ++ lo ++ ", \"hi\": " ++ hi ++
    ", \"lb\": " ++ lb ++ ", \"threshold\": [0.0]}"

-- Report parsing and field-validation failures before any
-- prune comparison.
def tryLeaf (label text : String) : IO Unit := do
  match DecimalJson.parse text with
  | .error e => IO.println s!"{label}: not JSON ({e})"
  | .ok value =>
    try
      let box ←
        IO.ofExcept (parseEndpoints "leaf" value)
      let lb ← IO.ofExcept do
        let lbValue ← value.field "lb" "leaf"
        DecimalJson.Value.rats "leaf.lb" lbValue
      IO.println s!"{label}: dim={box.dim}, lb={lb}"
    catch e =>
      IO.println s!"{label}: rejected -- {e}"

#eval do
  tryLeaf "bundled leaf"
    (leafText "[-1.0, -1.0]" "[1.0, 1.0]" "[1.0]")
  tryLeaf "lb at infinity"
    (leafText "[-1.0, -1.0]" "[1.0, 1.0]" "[\"Infinity\"]")
  tryLeaf "lo above hi"
    (leafText "[1.0, -1.0]" "[-1.0, 1.0]" "[1.0]")
  tryLeaf "center/eps box"
    ("{\"center\": [0.0, 0.0], \"eps\": 1.0, " ++
      "\"lb\": [1.0], \"threshold\": [0.0]}")
```

```leanOutput parseLayer (whitespace := lax)
bundled leaf: dim=2, lb=#[1]
lb at infinity: rejected -- leaf.lb[0]: expected a number
lo above hi: rejected -- leaf: invalid interval at coordinate 0:
  [1, -1]
center/eps box: rejected -- leaf: expected endpoint fields
  (`lo`, `hi`), not `center` or `eps`
```

These failures concern the representation. The reader accepts only JSON numbers, or strings holding
one, as bounds, so $`+\infty` can't enter the prune comparison as a claimed lower bound. It also
rejects a box with reversed endpoints, and `Box.isSubbox` checks endpoint order as well.

The region parser accepts endpoint boxes only. The exporter must convert a center-and-radius
description using $`\epsilon` first, which keeps explicit which region the resulting endpoints
describe.

## Witness Indices

An explicit index makes the producer's chosen witness part of the claim. Consider a leaf with bound
`0.0` at coordinate `0` and bound `1.0` at coordinate `1`, both compared with threshold `0.0`:

```lean (name := searchVsWitness)
-- Searching may use coordinate one, whose lower bound
-- clears its threshold.
#eval isThresholdRefuted
  ([0.0, 1.0] : Tensor ℚ [2]) [0.0, 0.0]
-- A recorded witness at coordinate zero must pass at that
-- exact coordinate.
#eval isThresholdRefuted
  ([0.0, 1.0] : Tensor ℚ [2]) [0.0, 0.0] (some 0)
```

```leanOutput searchVsWitness
true
```

```leanOutput searchVsWitness
false
```

The two forms decide different statements about the same leaf. The searching form accepts because
coordinate `1` passes. The witnessed form checks coordinate `0`, where $`0.0>0.0` is false. "Some
coordinate exceeds its threshold" is a statement about the leaf, and "the coordinate the producer
named exceeds its threshold" is a statement about the producer's claim, so the second detects a
recorded wrong witness. When the index is omitted, which the schema permits, the checker uses the
searching form.

Leaf nesting has the form

$$`B_\ell\subseteq B_{\mathrm{root}}.`

At the artifact level, the checker also requires coverage:

$$`B_{\mathrm{root}}\subseteq\bigcup_\ell B_\ell.`

For a semantic margin property, the target statement is

$$`\forall x\in B_\ell,\qquad c^\top f(x)\ge threshold.`

The leaf checker doesn't establish that quantified statement. It accepts when the exported boxes and
witness fields are coherent, every represented leaf passes the finite comparison
$`lb_i>threshold_i`, and the leaves cover the root. Without the provenance of the lower bounds there
is no semantic root-region proof, and in this format the certificate is structural.

Containment and coverage point in opposite directions. Containment prevents a leaf from making
claims outside the named problem, and coverage prevents parts of that problem from being omitted.
Two leaves can both lie inside a square while leaving an unrepresented strip between them. Every
local check passes, yet no leaf says anything about an input in the strip, and the artifact-level
coverage check rejects exactly this case.

The existential prune rule also has to be read in the producer's property convention. If an unsafe
specification is a conjunction of inequalities, falsifying one of them rules out that unsafe case,
which explains the form "there exists a coordinate". It doesn't mean that beating any one competitor
establishes multiclass robustness. Encoding the intended property expressions and their thresholds
is the producer's job, since the checker sees the supplied arrays and not the logical construction
that gave them meaning.

# Pruning In `auto_LiRPA`

An external verifier compares lower bounds with thresholds when it decides whether to prune a
domain. `auto_LiRPA`, for example, exposes α-CROWN bounds through `compute_bounds`
{Informal.citep autolirpa2020}[]. If the model's outputs are the property expressions compared with
`threshold`, the leaf format's pruning condition is:

```
# Compute bounds on the property expressions represented by
# this bounded model.
lb, ub = bounded_model.compute_bounds(x=(bounded_x,), method="alpha-CROWN")
prunable = (lb - threshold > 0).any(dim=1)
```

A row passes when at least one lower bound exceeds its threshold. This call computes bounds for the
supplied domain, while the full α,β-CROWN verifier also manages branching and split constraints.
For each exported terminal domain, the artifact records the resulting bounds and thresholds.

Repeating the threshold comparison in Lean can detect a malformed witness or a serialization error,
but it can't establish that propagation produced a sound `lb`, since a wrong bound may still exceed
its threshold. The Lean checker is an independent implementation of containment, dimensions,
witness indices, margins and prune comparisons, so it catches disagreements in the recorded data,
although producer and checker may still share a misunderstood convention. At `v0.1` the artifact
contains neither the network nor its bound transfers, so the checker can't recompute the lower
bound.

When the producer supplies `witness_idx`, the checker validates that coordinate without searching
for a replacement, and omitting it requests the existential check. In both modes, after all leaves
pass, `leavesCoverRoot` checks coverage on the closed grid cut out by the endpoints (skipping
coordinates spanned fully by every leaf), and it returns an error if the grid exceeds one million
cells.

# Levels Of Checking

For an exported lower bound, the leaf artifact's check is $`lb_i>threshold_i`. A stronger artifact
would also check that $`lb_i` is a sound lower bound for the graph on the leaf. The checker designs
establish progressively stronger claims:

- *Structural checking:* the artifact is self-consistent and each exported witness passes its
  stated arithmetic test, with the leaves covering the root. This is what `abcrown-leaf` provides.
- *Recompute and compare:* the artifact contains a network and enough node data for Lean to
  reproduce the bound calculation. TorchLean's interval node checker recomputes the complete trace
  with FloatLib binary32, and interval entries must contain the authoritative trace. The CROWN
  replay diagnostic lists where affine entries differ from a binary32 replay, and it is not a
  verdict.
- *Proof-backed soundness:* checker acceptance supplies the exact hypotheses of a theorem that
  encloses the graph semantics. This requires a proved local transfer for every supported
  operator, plus a lowering correspondence and any required floating-point bridge.

All three levels can share one producer workflow, but they support different claims. The level
needed follows from the conclusion wanted. Whether an exporter preserved its witness index and
margin can be answered from the leaf artifact. Whether an affine coefficient came from the stated
network needs a replay format that identifies the graph and parameters. Whether the resulting bound
holds for every real input in a leaf needs a soundness theorem connecting the transfer rules to the
real-valued network.

## Recomputing Interval Bounds

Recompute-and-compare checking rests on running the bound pass again inside Lean. A two-layer affine
graph with two inputs, a hidden layer of width two and one output shows the pass on the unit square:

```lean (name := ctIbp)
-- Input node, two-coordinate affine layer, and
-- one-coordinate affine output. Nodes 1, 2, 4 and 5 are
-- the weights and biases.
def ctGraph : Except String IR.Graph :=
  let (b, x) :=
    ({} : IR.Graph.Builder).input 0 (.value [2])
  let (b, w1) := b.const (.value [2, 2])
  let (b, bias1) := b.const (.value [2])
  let (b, h) := b.op
    (TorchLean.Op.linear (lead := []) (inDim := 2)
      (outDim := 2)) [w1, bias1, x]
  let (b, w2) := b.const (.value [1, 2])
  let (b, bias2) := b.const (.value [1])
  let (b, y) := b.op
    (TorchLean.Op.linear (lead := []) (inDim := 2)
      (outDim := 1)) ([w2, bias2] ++ h)
  b.build y.toArray

-- The weights of both layers, at the constant nodes that
-- read them.
def ctW1 : TorchLean.Tensor Float [2, 2] :=
  [[1.0, 1.0], [1.0, -1.0]]
def ctB1 : TorchLean.Tensor Float [2] := [0.0, 0.0]
def ctW2 : TorchLean.Tensor Float [1, 2] := [[1.0, 1.0]]
def ctB2 : TorchLean.Tensor Float [1] := [0.0]

def ctPayload : IR.Payload Float :=
  { const? := fun
      | 1 => some ⟨.value [2, 2], ctW1⟩
      | 2 => some ⟨.value [2], ctB1⟩
      | 4 => some ⟨.value [1, 2], ctW2⟩
      | 5 => some ⟨.value [1], ctB2⟩
      | _ => none }

-- Both hidden coordinates depend on the same input square.
def ctBox : CROWN.FlatBox Float :=
  ⟨2, [-1.0, -1.0], [1.0, 1.0]⟩

-- Propagate the square and read the boxes by node id.
def ctBoxes :
    Array (Option (CROWN.FlatBox Float)) :=
  match ctGraph with
  | .ok g => runIBP g ctPayload (inputSeeds g [ctBox])
  | .error _ => #[]

def ctShow
    (b : Option (CROWN.FlatBox Float)) :
    String :=
  match b with
  | none => "no box"
  | some B => s!"{repr B.box.lo} .. {repr B.box.hi}"

-- Inspect the hidden-node box first, then the output-node
-- box.
#eval ctShow ctBoxes[3]!
#eval ctShow ctBoxes[6]!
```
```leanOutput ctIbp
"[-2.000000, -2.000000] .. [2.000000, 2.000000]"
```
```leanOutput ctIbp
"[-4.000000] .. [4.000000]"
```

The weights and biases sit in the payload at the constant nodes 1, 2, 4 and 5. The pass seeds the
input node with the box and applies each operation's transfer rule in order, so the hidden layer is
node 3 and the output node 6. The hidden box is exact coordinatewise: the hidden coordinates are
$`x_0+x_1` and $`x_0-x_1`, and both range over $`[-2,2]` on the unit square. The output box
`[-4, 4]` is sound for the real affine computation, but loose.

## The Dependency Problem

The network computes $`(x_0+x_1)+(x_0-x_1)`, which is $`2x_0`, so its range on the unit square is
$`[-2,2]`. Evaluating the same graph at the four corners confirms it:

```lean (name := ctCorners)
-- Evaluate with the same graph and payload used to
-- construct the interval boxes.
def ctRun (x : TorchLean.Tensor Float [2]) :
    Except String Float := do
  let g ← ctGraph
  match ← g.eval ctPayload [⟨.value [2], x⟩] with
  | [⟨⟨.value, [1]⟩, t⟩] =>
    pure (TorchLean.Tensor.getScalar t 0)
  | _ => throw "expected one vector of length one"

#eval [ctRun [1.0, 1.0], ctRun [1.0, -1.0],
  ctRun [-1.0, 1.0], ctRun [-1.0, -1.0]]
```
```leanOutput ctCorners (whitespace := lax)
[Except.ok 2.000000, Except.ok 2.000000, Except.ok (-2.000000), Except.ok (-2.000000)]
```

The function is linear, so its extremes are at the corners, and they are $`\pm2`. IBP's $`\pm4` is a
factor of two too wide on a network with two layers and no activation. The second layer treats its
inputs as independent intervals although they share the inputs $`x_0` and $`x_1`, and the
cancellation of $`x_1` is invisible to a rule that sees only endpoints. This is the dependency loss
of {ref "verification"}[*Neural Network Verification*], with a sum instead of a difference in the
second layer. It is why linear relaxation methods such as CROWN {Informal.citep crown2018}[] keep a
symbolic affine form instead of a pair of numbers, and why IBP-trained networks
{Informal.citep gowal2018}[] are trained to make interval bounds tight instead of relying on them
being tight.

Containment checks preserve the direction of an enclosure. If the supplied interval encloses the
authoritative recomputation, it may be looser and still valid. An imported interval that is narrower
needs additional justification, and agreement with part of the recomputed range isn't enough. So
the node checker allows interval side data to widen but rejects shrinking, and it doesn't certify
that an accepted interval is tight.

## IBP Soundness Theorem

A recomputed interval becomes a semantic enclosure when the pass has a soundness theorem whose
hypotheses are satisfied. At `ℝ` the interval pass has the following theorem:

```lean (name := ctThm)
-- Inspect the hypotheses that turn real interval
-- propagation into enclosure.
#check @CROWN.Op.runIBP_encloses_of_run
```
```leanOutput ctThm (whitespace := lax)
@runIBP_encloses_of_run : ∀ {G : IR.Graph} {P : IR.Payload ℝ}
  (seeds : ℕ → Option (CROWN.FlatBox ℝ)) (inputs : List (ErasedValue ℝ))
  (values : Array (List (ErasedValue ℝ))),
  NoBackendEnclosure G →
    (∀ (id k : ℕ) (p : Port),
        (G.nodes IR.Node)[id]? = some (IR.Node.input k p) →
          ∀ (B : CROWN.FlatBox ℝ),
            seeds id = some B →
              ∀ (x : ErasedValue ℝ) (y : Port.Carrier ℝ p)
                  (v : CROWN.FlatTensor ℝ),
                inputs[k]? = some x → p.read x = Except.ok y → flatOf ⟨p, y⟩ = some v →
                    Directed.Encloses B v) →
      G.run P inputs = Except.ok values →
        ∀ id < (G.nodes IR.Node).size,
          ∀ (B : CROWN.FlatBox ℝ),
            (certify G P seeds)[id]! = some B →
              (runIBP G P seeds)[id]! = some B ∧
                ∀ (v : CROWN.FlatTensor ℝ), runValue? values id = some v →
                    Directed.Encloses B v
```

The premises are as follows. `NoBackendEnclosure G` excludes tanh, sigmoid, sine and cosine, whose
rules in the pass are the backend's enclosures and not the certificate checker's. Such an operator
doesn't make the theorem false, only inapplicable. The seed premise says that the seed boxes contain
the inputs of the run, and for a property over an input region it must hold throughout that region.
The run must succeed: `G.run P inputs` returns the values of every node. There is no ordering
premise, because a successful run reads every reference from an earlier node.

Read literally, the conclusion says: for a valid node `id` and a box `B`, if the certificate
`Op.certify G P seeds` contains `some B` at that node, then the interval pass contains `some B`
there too, and `Directed.Encloses B v` holds for every value `v` the run has at that node. Here
`some` is the `Option` constructor recording that a result exists at that position. A node without a
certificate box gets no claim, so the theorem doesn't promise that every node is bounded. The
proposition `Directed.Encloses B v` says that the box has the value's width and that every
coordinate of the value lies between the corresponding endpoints. It says nothing about how close
those endpoints are to the true extrema, which is why the loose `[-4, 4]` is still a valid enclosure
in the example above.

The statement is over $`ℝ`. The `ctGraph` example used `Float`, and applying the real theorem to a
rounded pass requires an arithmetic bridge. Backends with `LawfulBoundOps` and
`LawfulNonlinearBoundOps` have the full forward theorem `Op.Directed.encloses_of_run` (the rounded
reals `Rounded format` satisfy these scalar requirements). It covers every operator the pass boxes,
given a real payload holding the real value of each rounded constant and enclosed inputs, and
establishes enclosure for every returned box without assuming intermediate enclosures. For an
objective of the output's width and an input box enclosing graph input `0`,
`Op.backwardObjectiveBox?_of_run` carries these enclosures through the backward sweep and final
interval evaluation, taking the node equations from the same run. Its successful result encloses the
real objective, but neither theorem promises a result for every graph or a particular tightness.

Host `Float` has no such lawful arithmetic instance. Using FloatLib binary32 in the node checkers
fixes the reference binary32 operations for replay, but doesn't by itself provide that bridge.
{ref "fp32-soundness"}[*Float32 Soundness*] develops the distinction.

The leaf artifact carries no graph or transfer evidence, so this theorem can't be applied to it.
The CROWN replay diagnostic has a theorem, `CROWNNode.replayAgrees_spec`, establishing that the
certificate's affine table is its binary32 replay table, but no real enclosure follows from it. The
CROWN node verdict `CROWNNode.check` decides with `FiniteArtifact.isAccepted` instead, and
`FiniteArtifact.isAccepted_graph_sound` proves its requested output inequalities for every real
input in the box, on linear/ReLU chains.

# Checker Interfaces

The signatures show which checkers receive a network and which read only the artifact. The leaf
entry point takes a file path:

```lean (name := leafEntry)
-- This checker receives a path, and the leaf format
-- supplies no network graph.
#check @AbCROWNLeaf.check
```

```leanOutput leafEntry
AbCROWNLeaf.check : String → IO Report
```

`String → IO Report` means "given a path, perform an IO action that returns a report". Each checker
returns a `Report`, either `accepted claim lines` or `rejected reason lines` (`Report.isAccepted`
tells them apart). The lines describe the checks, and the claim says what an acceptance establishes:
the producer's consistency (`AbCROWNLeaf.check`), a reference replay at the checker's scalar
(`IBP.check`, `IBPNode.check`), or exact-real safety (`CROWNNode.check`), the only one about the
real graph. The checkers print nothing, so another Lean workflow can inspect the report. The
`verify` CLI prints the lines and raises `IO.userError` with the reason, so a failing leaf gives an
unsuccessful shell exit. An exception signals a file that the checker can't read in its format, and
it can occur before any report exists.

```lean (name := nodeEntries)
-- Check one host-Float output box, with an optional
-- input-subdivision request.
#check @IBP.check
-- Replay every supplied interval node of an operator graph
-- with binary32 constants.
#check @IBPNode.check
-- Decide a CROWN certificate on exact rational transfers.
#check @CROWNNode.check
-- List where the affine CROWN transcript differs from the
-- binary32 replay.
#check @CROWNNode.replayDiagnostic
-- The parsed CROWN certificate, with optional ReLU phases.
#check @Certificate.CROWNNode
```

```leanOutput nodeEntries (whitespace := lax)
@IBP.check : IR.Graph →
  IR.Payload Float → List (CROWN.FlatBox Float) → ℕ → String →
  optParam (Option (ℕ × ℕ)) none → IO Report
```

```leanOutput nodeEntries (whitespace := lax)
IBPNode.check : IR.Graph →
  IR.Payload
      (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee (FloatFormat.Encoding.ieee.defaultBias 8)
        IBPNode.read._proof_1 IBPNode.read._proof_2 IBPNode.read._proof_3
        IBPNode.read._proof_4) →
    List
        (CROWN.FlatBox
          (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee
            (FloatFormat.Encoding.ieee.defaultBias 8)
            IBPNode.read._proof_1 IBPNode.read._proof_2 IBPNode.read._proof_3
            IBPNode.read._proof_4)) →
      String → IO Report
```

```leanOutput nodeEntries (whitespace := lax)
CROWNNode.check : IR.Graph →
  IR.Payload
      (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee (FloatFormat.Encoding.ieee.defaultBias 8)
        CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
        CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4) →
    CROWN.FlatBox
        (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee (FloatFormat.Encoding.ieee.defaultBias 8)
          CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
          CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4) →
      FiniteArtifact.Query → String → IO Report
```

```leanOutput nodeEntries (whitespace := lax)
CROWNNode.replayDiagnostic : IR.Graph →
  IR.Payload
      (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee (FloatFormat.Encoding.ieee.defaultBias 8)
        CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
        CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4) →
    List
        (CROWN.FlatBox
          (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee
            (FloatFormat.Encoding.ieee.defaultBias 8)
            CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
            CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4)) →
      String → IO (Array String)
```

```leanOutput nodeEntries
CROWNNode : Type
```

The node checkers all receive a graph and its parameters, so they can recompute bounds for a
supplied network. `IBPNode.check` and `CROWNNode.replayDiagnostic` take a graph of registered
operators, its payload of `ExecFloat.Binary 8 23` constants and one input box per graph input, and
compare against a specified binary32 execution. A producer using different rounding or reduction
rules may disagree with that replay. `CROWNNode.check` takes the box of graph input `0` and the
requested output inequalities, a `FiniteArtifact.Query`, and compares nothing with a replay.
`IBP.check` uses host `Float` and takes the index of a graph output, and its artifact stores the box
of that output, not a trace for every node. In its signature, `optParam ... none` displays a
defaulted argument: callers may omit the optional refinement request. The replay diagnostic ends in
`IO (Array String)`, its list of differences, and `CROWNNode : Type` is a data type, not a checker
or a theorem.

Both node formats index their arrays by operator-node id: entry `i` belongs to node `i` of the
operator graph, including the constant nodes of parameters and masks. In `ibp` and `crown`, a node
whose output `0` holds scalar values (every numeric constant included) must have an entry, and a
node whose output `0` holds Booleans, indices or integers (such as an attention mask) must have
`null`. `alpha` and `phases` are optional arrays: an absent one is `null` at every node, and a
`null` entry gives its node no α vector or no phases. Every constant node must also have its
constant in the payload. Input boxes are given in graph input order (one per graph input index),
not by node id.

The checkers read each box endpoint and affine coefficient as its rounded binary32 value, not as
its real value: the decimal is converted once as in IEEE 754-2019 section 5.12 (outward for a box
endpoint and to nearest for a coefficient), and it overflows as section 7.4 says for that rounding
direction. To nearest, a magnitude of at least `2 ^ 128 - 2 ^ 103` (halfway between the largest
finite value and `2 ^ 128`) is the infinity of its sign, and a smaller one is finite. So `1e39` is
`+∞` as an upper endpoint or a coefficient and the largest finite value as a lower endpoint (and
`-1e39` symmetrically). For the infinities, the writers `NodeReplay.flatBoxToJson` and
`NodeReplay.affineBoundsToJson?` emit `±1e39`. The replay diagnostic reports a `crown` entry that
differs from Lean's replay in any bit. Matrix entries must be finite, and an offset may be the
infinity that bounds nothing on its side (`-∞` in `loC` and `+∞` in `hiC`), but the other infinity
is refused. `CROWNNode.check` refuses an infinite coefficient in every entry it decodes: those of
the input node and of the `Op.linear` and `Op.relu` nodes.

`IBPNode.check` and `CROWNNode.replayDiagnostic` differ only in their results, and no signature
encodes an artifact kind. The node schemas don't require a distinguishing `format` field: the
selected checker parses its fields and recomputes its own rules. Callers must therefore choose the
intended checker, and shared or extra JSON fields don't establish that choice.

`abcrown-leaf` is for branch-and-bound leaf summaries. `IBP.check` checks a compact Float
output-bound artifact against a supplied graph of registered operators, its payload and its input
boxes. `IBPNode` replays per-node interval data with FloatLib binary32. `CROWNNode` adds affine
CROWN data and optional ReLU phase tags already justified by the IBP intervals. Its diagnostic
replays α-CROWN bounds, with no β multipliers or branch splits, and its verdict checks the affine
data against exact rational transfers. These formats are related, but they aren't interchangeable
transcripts.

A report of an accepted artifact should name the checker and the condition it established:

- `abcrown-leaf` checks a structural leaf artifact.
- `IBPNode.check` recomputes the authoritative binary32 interval trace and requires the imported
  node boxes to contain it.
- `CROWNNode.check` accepts exactly when `FiniteArtifact.isAccepted` does
  (`CROWNNode.verdict_isAccepted_iff`).
  That decision checks the affine bounds of a CROWN certificate on a linear/ReLU chain against
  exact rational transfers, and `FiniteArtifact.isAccepted_graph_sound` proves the requested output
  inequalities for every real input in the box.
- `CROWNNode.replayDiagnostic` is not a verdict. It recomputes α-CROWN transfers for the supported
  CROWN fragment, validates any IBP-stable phase tags, and lists where the affine transcript
  differs from the binary32 replay. Parsed interval side data may widen the recomputed boxes but
  may never shrink them. Decimal endpoints are first rounded outward to binary32. Lean's replay
  rounds to nearest, so an empty list does not show that the affine bounds enclose the graph.
- graph soundness theorems apply only when the certificate format and graph fragment supply the
  hypotheses those theorems demand.

# File Format: `abcrown_leaf_artifact_v0_1.json`

Top-level object:

```
{
  "format": "abcrown_leaf_artifact_v0_1",
  "input_dim": 2,
  "root": { "lo": [-4.8, -10.8], "hi": [4.8, 10.8] },
  "leaves": [
    {
      "lo": [...],
      "hi": [...],
      "lb": [...],
      "threshold": [...],
      "witness_idx": 0,
      "witness_margin": 0.123
    }
  ]
}
```

Semantics:

- `root` describes the input box being verified.
- For real verification runs, pass the original input-property box as `root`. If the raw dump
  doesn't contain a root, the exporter can infer the componentwise leaf envelope as a structural
  fallback, but that fallback is only the envelope of the represented leaves.
- Each `leaf` is a sub-box of `root`, and together the leaves must cover `root`.
- The root and every leaf must contain finite coordinates ordered coordinatewise ($`lo_i\le hi_i`),
  and the leaf array must be nonempty.
- `lb` and `threshold` are the lower bounds and thresholds reported by the external producer for
  that leaf at the moment it was pruned or verified.
- The exported prune test passes iff $`\exists i,\;lb_i>threshold_i`, which is a comparison of
  producer-supplied fields, not proof of a network bound.
- `witness_idx` and `witness_margin` are an optional convenience witness for the prune check:
  $`witness\_margin=lb_{witness\_idx}-threshold_{witness\_idx}`. When `witness_idx` is present, the
  checker validates that exact coordinate and doesn't search for a different witness. When
  `witness_margin` is present, it must accompany the index and agree with the recomputed margin up
  to the schema tolerance.

The schema leaves out the network graph, α slopes, ReLU phases and per-node affine forms on purpose.
It is a *leaf artifact*, not a full proof certificate: it records enough to check the
terminal-domain bookkeeping exported by the producer, and it doesn't replay the producer's bound
propagation.

The listing uses `...` where each producer supplies its own arrays, so it illustrates the schema and
isn't a file to parse (the bundled sample is the complete example). `input_dim` governs the endpoint
lengths, while each leaf's `lb` and `threshold` must have matching lengths of their own. That second
length is the number of property expressions and can differ from `input_dim`. The format tag selects
this interpretation of the fields, but it doesn't attach a soundness proof to their numeric
contents.

# Converting Producer Output

The format and the checker's statement are defined here, and the producer workflow uses
`scripts/verification/abcrown/export_leaf_artifact.py` to convert terminal domains into this schema,
either from the command line or from inside the producer process. The exporter accepts several field
names used by external producers. This example gives the root endpoints as `x_L` and `x_U`, terminal
domains under `domains`, and lower bounds as `lower_bounds` with thresholds under `rhs`:

```
{
  "x_L": [-1.0, -1.0],
  "x_U": [1.0, 1.0],
  "domains": [
    { "x_L": [-1.0, -1.0], "x_U": [0.0, 1.0], "lower_bounds": [0.42], "rhs": [0.0] },
    { "x_L": [0.0, -1.0], "x_U": [1.0, 1.0], "lower_bounds": [1.37], "rhs": [0.0] }
  ]
}
```

Converting and checking it in one command:

```terminal +output
$ python3 scripts/verification/abcrown/export_leaf_artifact.py \
    --input raw_dump.json --out exported.json --check
Wrote TorchLean alpha-beta-CROWN-style leaf artifact to exported.json
[artifact] Checked 2 leaves: ok=2, bad=0
[artifact] consistent: the leaves cover the root and every leaf clears its threshold.
[artifact] The lower bounds are the producer's claims; TorchLean did not recompute them.
```

The exporter reads the root box from the top level instead of inferring it from the leaves, so the
checked containment claim is about the input property the verifier was given, not about the envelope
of the exported leaves. It computes `witness_idx` from the bounds it receives and leaves out the
optional `witness_margin`, so the checker recomputes each margin (here `0.42` and `1.37`) exactly
from the file's decimals. {ref "twostage"}[*Two-Stage Verification*] documents the accepted field
names, the root fallback, the treatment of numbers and the other input forms of the exporter.

`scripts/lake.sh exe verify -- list` shows the other registered certificate and workflow checkers,
including the IBP certificate (`ibp-cert`), PINN, spline, ODE and TorchLean-to-IR robustness paths.
{ref "verification"}[*Neural Network Verification*] gives the theorem chain needed for a semantic
robustness result.

# References

For terminal subdomains and pruning, the branch-and-bound framework of {Informal.citet bunel2020}[]
provides context. The cited β-CROWN, LiRPA and proof-carrying-code work describes the bound methods
and the separation of producer and checker.

The [α,β-CROWN project](https://github.com/Verified-Intelligence/alpha-beta-CROWN) contains the
producer implementation whose terminal-domain output the exporter reads.

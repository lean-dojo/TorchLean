import VersoManual
import FloatLib
import TorchLean.Verify.Lyapunov
import TorchLean.Tensor.Context.Real
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.LinearAlgebra
-- The coverage experiment below calls the same array predicates the leaf checker calls, so it
-- imports them rather than restating them. If one of those predicates changes meaning, this
-- chapter's output changes with it.
import TorchLean.Verify.Tensor
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.Tensor.Constructors

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open CROWN
open TorchLean.Lyapunov
open Tensor
-- Tensor predicates for the coverage experiment.
open Verification
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: external computation of verification evidence followed by checking in Lean. -/

#doc (Manual) "Two-Stage Verification" =>
%%%
tag := "twostage"
file := "Two-Stage-Verification"
%%%

In a two-stage workflow, an external tool computes verification evidence and Lean checks it
independently. The first stage may split boxes, optimize relaxations and run GPU kernels before it
finds a bound. The second stage discards that search history and checks a finite artifact. What the
check concludes depends on what the artifact records: which model and region were checked, what
bound is claimed on each part of the region, and what evidence justifies those bounds. Failed search
attempts add nothing to that.

Keeping the stages apart is useful even when both run on the same machine. Search code is organized
around finding useful evidence, and checking code around the conditions that make the evidence
valid, so the search heuristic can change while those conditions stay fixed. Changing the model, the
input region or the interpretation of the scores changes the claim, though, even when the JSON keeps
the same field names.

The producer may be complicated:

```
trained model + input property
  -> external verifier
  -> branch-and-bound leaves and claimed lower bounds
```

The consumer should be narrow:

```
JSON artifact
  -> finite parser
  -> schema and local predicate checks
  -> accept or reject
```

This separation of producer and checker follows proof-carrying code {Informal.citet necula1997}[].
TorchLean's workflows implement different parts of it. The leaf workflow checks a summary of
terminal domains produced by α,β-CROWN, and the Lyapunov controller workflow runs training and bound
propagation entirely in Lean.

# Untrusted Search, Trusted Checking

A search procedure decides where to spend computation. The branch-and-bound method of α,β-CROWN
{Informal.citep betacrown2021}[], for example, refines relaxations and splits domains until it can
prune them or must keep searching. A sound certificate checker lets those choices remain untrusted:
any accepted evidence implies the property, however it was found.

For a leaf, the semantic claim is that a margin bound holds at every point of its sub-box, a
quantified statement about a fixed network. A finite artifact may carry evidence for it, but
checking only the exported endpoints and margins doesn't establish it.

TorchLean's leaf format checks a narrower set of facts: dimensions, containment, root coverage,
witness indices and comparisons among exported numbers. It detects inconsistent fields. A
consistently misapplied sign or axis convention can still pass, because the artifact contains no
network or transfer rules to check the convention against.

"Checked by Lean" covers everything from parsing a JSON file to replaying every bound computation
and deriving a theorem, and the leaf checker is near the parsing end.
{ref "certificates"}[*Verification Certificates*] derives the checker's predicates one at a time.
Here we start one step earlier, at the producer, and follow the data to the checker.

# Exporting Terminal Domains

Terminal-domain data from the external verifier is converted to TorchLean's schema by the adapter
{src "scripts/verification/abcrown/export_leaf_artifact.py"}[`export_leaf_artifact.py`], which
accepts the field names external tools use, normalizes them, computes a witness coordinate and
writes the checked format.

The bundled raw dump uses α,β-CROWN's field names, not TorchLean's:

```
{
  "root": {
    "lo": [-1.0, -1.0],
    "hi": [1.0, 1.0]
  },
  "domains": [
    {
      "x_L": [-1.0, -1.0],
      "x_U": [1.0, 1.0],
      "lower_bounds": [1.0],
      "thresholds": [0.0]
    }
  ]
}
```

The whole path from producer to checker runs with one command:

```terminal
# Normalize the bundled terminal-domain dump and check the
# resulting leaf document.
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input TorchLeanExamples/Verification/AbCROWN/example_raw_leaf_dump.json \
  --out /tmp/torchlean-abcrown-artifact.json \
  --check
```

`--check` runs the leaf checker (`scripts/lake.sh exe verify -- abcrown-leaf`) on the file the
exporter just wrote. The exporter writes:

```
{
  "format": "abcrown_leaf_artifact_v0_1",
  "input_dim": 2,
  "leaves": [
    {
      "hi": [1.0, 1.0],
      "lb": [1.0],
      "lo": [-1.0, -1.0],
      "threshold": [0.0],
      "witness_idx": 0
    }
  ],
  "root": {
    "hi": [1.0, 1.0],
    "lo": [-1.0, -1.0]
  }
}
```

On disk the file is taller than this listing, because the writer puts one array element per line.
The field names and their order are the real ones. The writer sorts keys, so two runs of the
exporter on the same input produce byte-identical files, which makes the artifact diffable in review
and hashable in a report.

*Field names.* A leaf's lower box may arrive as `lo`, `input_lo`, `x_L`, `x_l`, `domain_lo` or
`lower`, its upper box as `hi`, `input_hi`, `x_U`, `x_u`, `domain_hi` or `upper`, its lower bounds
as `lb`, `lower_bound`, `lower_bounds`, `output_lb` or `margin_lb`, and its threshold as
`threshold`, `thresholds`, `rhs` or `unsafe_threshold`, with a top-level `default_threshold` for
leaves that give none. The domain list and the root box have spellings of their own. A record that
lacks a field it needs raises `ArtifactExportError`, and so does a record that gives two spellings
of one field different values, with an error naming both keys. Two spellings of one value are read
as one. Numbers agree by their exact value, and `true` is not the number `1`. The adapter doesn't
check that a producer used a field with the meaning its name suggests. Lean's parser receives the
normalized spelling.

*Input forms.* Besides an object with a list of domains, the exporter accepts a dump that is a
single leaf with no list, whose root and `default_threshold` it reads as a list's are, and JSON
Lines with one domain per line, since producers stream terminal domains as they close them.

*Numbers pass through unchanged.* The adapter reads each JSON number as the decimal it spells, a
binary float handed to `write_abcrown_leaf_artifact` (of any width, NumPy's `longdouble` included)
as the binary rational it holds, and a `Fraction` with a finite decimal expansion as itself, and
writes each back as the same rational, because the checker compares those rationals. A leaf ending
at `1.0000000000000001` therefore still escapes a root ending at `1`, although both round to the
binary64 `1`. Booleans, numeric strings and fractions such as `1/3` are refused as bounds.

*The witness is computed, not trusted.* The adapter picks the coordinate with the largest positive
margin `lb[i] - threshold[i]`, compared exactly, and records its index. So `lb = [1e308, 2]` over
`threshold = [-1e308, 1]` gets a witness, although `1e308 - (-1e308)` overflows binary64. It leaves
out the optional `witness_margin`, so the checker recomputes the margin exactly from the file's
decimals. When the index is present, the checker validates that coordinate, and when it is omitted
(the schema permits that too) the checker searches for a positive margin. Neither route validates
the underlying network bound.

A `witness_margin` added by hand must come with a witness index, and the checker compares it with
the recomputed margin at an absolute tolerance of `1e-6`. That is bookkeeping agreement, not exact
equality. The strict test `lb[i] > threshold[i]` itself uses no tolerance.

For the bundled domain the margin is `1.0 - 0.0 = 1.0`, so index zero is the only possible witness.
`input_dim = 2` comes from the two endpoint coordinates, while the bound and threshold arrays have
length one, so the domain is two-dimensional and carries one property expression. The converter can
establish those lengths and arithmetic relations from the supplied data, but not which network
expression the producer placed in the one-element bound vector.

*A leaf with no positive margin is rejected at export time.* Here is a domain whose lower bound is
below its threshold:

```
{
  "root": { "lo": [-1.0, -1.0], "hi": [1.0, 1.0] },
  "domains": [
    {
      "x_L": [-1.0, -1.0], "x_U": [1.0, 1.0],
      "lower_bounds": [-0.25], "thresholds": [0.0]
    }
  ]
}
```

Saved as `/tmp/torchlean-raw-nowitness.json`, it is exported with:

```terminal
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input /tmp/torchlean-raw-nowitness.json \
  --out /tmp/torchlean-nowitness.json
```

The exporter fails before writing the artifact. Leaves in this format carry positive witnesses, so a
domain without one can't be encoded. For a root-region claim, dropping the domain doesn't repair the
failure: its region still needs coverage and a valid bound.

To instrument a verifier in place, call the function the same script exposes:

```
# Call the adapter after collecting terminal leaves from the
# external search.
from scripts.verification.abcrown.export_leaf_artifact import \
    write_abcrown_leaf_artifact

write_abcrown_leaf_artifact(
    root_lo=original_property_lo,
    root_hi=original_property_hi,
    leaves=terminal_verified_leaves,
    out_path="leaf_artifact.json",
)
```

The call goes after the search has collected its terminal leaves. TorchLean doesn't vendor
α,β-CROWN or the neural-controller repositories. Their Python, CUDA and solver dependencies stay in
their own environments, and the core Lean build needs only the exported JSON.

# Root Boxes And Coverage

The root endpoints identify the property region. The exporter takes the root passed on its command
line, then the one the dump records, and otherwise the envelope of the leaves, with a warning, since
the envelope changes what the containment check refers to. A dump that is a single leaf reads its
root as a list does, so a single leaf `[0, 1]` that records the root `[0, 2]` is checked against
`[0, 2]` and fails coverage. A dump that records its root both as a `root` object and as top-level
bounds must give the same box in both, or the adapter refuses it.

The next two-leaf dump splits the unit square down the middle and records no root:

```
{
  "domains": [
    { "x_L": [-1.0, -1.0], "x_U": [0.0, 1.0],
      "lower_bounds": [0.5], "thresholds": [0.0] },
    { "x_L": [0.0, -1.0], "x_U": [1.0, 1.0],
      "lower_bounds": [1.25], "thresholds": [0.0] }
  ]
}
```

Saved as `/tmp/torchlean-raw-2leaf.json`:

```terminal
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input /tmp/torchlean-raw-2leaf.json \
  --out /tmp/torchlean-2leaf.json --check
```

From the leaves, the adapter derives this root:

```
"root": { "lo": [-1.0, -1.0], "hi": [1.0, 1.0] }
```

Each leaf lies inside this envelope by construction. The check then establishes containment in the
derived box, but the box is no independent evidence of the original property region. For a claim
about that region, the run record must keep the original root.

A root twice as large as the region the leaves cover:

```terminal
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input /tmp/torchlean-raw-2leaf.json \
  --out /tmp/torchlean-2leaf-wide.json \
  --root-lo=-2,-2 --root-hi=2,2 --check
```

Together, the leaves cover $`[-1,1]^2`, and the declared property region is $`[-2,2]^2`. Every leaf
passes containment, but the checker rejects the artifact because the leaves don't cover the root.
Coverage is a condition on the union of all leaves, and the checker decides it from the supplied
endpoints without the producer's search tree.

An accepted `abcrown-leaf` artifact passes checks that *each listed leaf is a well-formed sub-box
of the declared root, the leaves cover that root, and each carries a witness that passes its own
arithmetic test.* The lower bounds themselves remain the producer's claims, and coverage doesn't
establish their validity for the network.

The wide-root example separates two conditions. Each leaf is a valid subdomain of the declared root,
but a point such as `(1.5, 0.0)` belongs to the root and to neither leaf, and even exact network
bounds on the leaves would say nothing about it. A root-region theorem takes an arbitrary root
input, finds a leaf containing it and applies the leaf's bound. Coverage supplies the middle step.

Coverage can also fail when the root is correct. The next dump records the intended root
$`[-1,1]^2` and two leaves that leave a strip in the middle uncovered, the kind of gap a lost
branch-and-bound subtree would leave.

```
{
  "root": {
    "lo": [-1.0, -1.0],
    "hi": [1.0, 1.0]
  },
  "domains": [
    { "x_L": [-1.0, -1.0], "x_U": [0.0, 1.0],
      "lower_bounds": [0.5], "thresholds": [0.0] },
    { "x_L": [0.5, -1.0], "x_U": [1.0, 1.0],
      "lower_bounds": [1.25], "thresholds": [0.0] }
  ]
}
```

Saved as `/tmp/torchlean-raw-hole.json`:

```terminal
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input /tmp/torchlean-raw-hole.json \
  --out /tmp/torchlean-hole.json --check
```

Both leaves pass the local containment and witness checks, yet neither contains a point whose first
coordinate lies strictly between `0.0` and `0.5`, so the separate coverage check of the CLI rejects
the artifact. With the same two local predicates the leaf checker uses, we can see why local checks
alone are insufficient:

```lean (name := tsCoverage)
/-- One entry of the artifact's `leaves` array, carrying
only the fields the checker reads. -/
structure ArtifactLeaf where
  lo : TorchLean.Tensor Float [2]
  hi : TorchLean.Tensor Float [2]
  lb : TorchLean.Tensor Float [1]
  thr : TorchLean.Tensor Float [1]
  idx : Nat

def holeRootLo : TorchLean.Tensor Float [2] := [-1.0, -1.0]
def holeRootHi : TorchLean.Tensor Float [2] := [1.0, 1.0]

def holeLeaves : List ArtifactLeaf :=
  [ { lo := [-1.0, -1.0], hi := [0.0, 1.0]
      lb := [0.5], thr := [0.0], idx := 0 },
    { lo := [0.5, -1.0], hi := [1.0, 1.0]
      lb := [1.25], thr := [0.0], idx := 0 } ]

-- The checker's two per-leaf predicates: nesting in the
-- root, and a witness that beats its threshold.
#eval holeLeaves.map fun L =>
  (Box.isSubbox holeRootLo holeRootHi L.lo L.hi,
   isThresholdRefuted L.lb L.thr (some L.idx))

/-- Pointwise membership in a closed box. -/
def inBox (lo hi p : TorchLean.Tensor Float [2]) : Bool :=
  Box.isOrdered lo p && Box.isOrdered p hi

-- A point of the declared root that no leaf contains.
#eval
  let p : TorchLean.Tensor Float [2] := [0.25, 0.0]
  (inBox holeRootLo holeRootHi p,
   holeLeaves.any fun L => inBox L.lo L.hi p)
```
```leanOutput tsCoverage (whitespace := lax)
[(true, true), (true, true)]
```
```leanOutput tsCoverage (whitespace := lax)
(true, false)
```

Both leaves pass both local checks, and `(0.25, 0.0)` lies in the root and in no leaf. The
experiment stops before the coverage check of the CLI. Even granting the claimed bound on each leaf,
the local checks leave the property on $`[-1,1]^2` unresolved.

Root coverage needs a separate check on the union of boxes, or evidence of a complete partition.
`leavesCoverRoot` collects the sorted distinct endpoints on each axis, as exact rationals, and
checks the resulting closed grid cells: every cell must lie in at least one leaf (axes on which
every leaf spans the root need no subdivision). It refuses a grid exceeding one million cells, so a
large artifact may need another representation or checking strategy. In several dimensions, sorting
by a single coordinate wouldn't suffice.

## Coverage In One Dimension

For these two leaves a one-dimensional calculation is enough. Both span the full height of the root,
so the question is whether their first coordinates cover $`[-1,1]`. We sort the segments by left
endpoint and sweep:

```lean (name := tsSweep)
/-- Check whether closed segments cover `[lo, hi]`.
Reject nonfinite endpoints and reversed intervals. -/
def covers1D (lo hi : Float)
    (segs : List (Float × Float)) : Bool :=
  if !(lo.isFinite && hi.isFinite && decide (lo ≤ hi) &&
      segs.all fun (a, b) =>
        a.isFinite && b.isFinite && decide (a ≤ b)) then
    false
  else
    let sorted :=
      segs.mergeSort fun (a, _) (b, _) => decide (a ≤ b)
    let rec go (reach : Float) :
        List (Float × Float) → Bool
      | .nil => false
      | (a, b) :: rest =>
        if decide (b < reach) then go reach rest
        else if decide (a ≤ reach) then
          if decide (hi ≤ b) then true else go b rest
        else false
    go lo sorted

-- The first coordinate of each leaf of the hole example.
#eval covers1D (-1.0) 1.0
  (holeLeaves.map fun L =>
    (L.lo.getScalar 0, L.hi.getScalar 0))

-- The same two leaves with the split point recorded right.
#eval covers1D (-1.0) 1.0 [(-1.0, 0.0), (0.0, 1.0)]

-- Extra segments cannot undo coverage.
-- A singleton still needs a segment.
#eval (covers1D 0 1 [(0, 1), (2, 3)],
  covers1D 0 0 [], covers1D 0 0 [(-1, 1)])
```
```leanOutput tsSweep
false
```
```leanOutput tsSweep
true
```
```leanOutput tsSweep
(true, false, true)
```

After the input checks and sorting, `reach` starts at the target's left endpoint. Segments ending
before it can't extend coverage and are skipped. The first segment that reaches it must also start
at or before it, or there is a gap. Each accepted segment extends the covered prefix, and reaching
`hi` completes the check. Returning `false` on an empty list means that a singleton target needs a
segment containing its point.

The first run finds the missing strip, and the corrected split covers the interval. The last three
cases check coverage with an extra disjoint segment and both outcomes for a singleton. These runs
illustrate the sweep. A verified coverage checker would also need a theorem relating its Boolean
result to membership in the union of the closed intervals.

Closed endpoints matter at a split: `[-1, 0]` and `[0, 1]` both contain the cut at zero, so no
boundary point is left uncovered.

For boxes split along several axes, even a correct interval checker can't decide coverage from one
projection. A multidimensional sweep has to track coverage of cross-sections, which involves
$`d-1` dimensional geometry. A split tree is a different approach: verify each split and show that
every branch ends in a represented leaf.

The checker reads each endpoint as the exact rational its decimal denotes, so the union test can't
miss a gap, however narrow. The decimals `0.1` and `0.10000000000000001` round to the same binary64
value, but leaves `[0, 0.1]` and `[0.10000000000000001, 1]` miss the points between them, and a
universal robustness claim can't ignore that gap. Recording split coordinates and values in a tree
would give the checker a direct partition witness without reconstructing the union geometrically,
but TorchLean's leaf workflow uses the endpoint grid and doesn't consume such a tree.

# Rejected Artifacts

{ref "certificates"}[*Verification Certificates*] evaluates the predicates one at a time inside
Lean. The command-line path can be exercised the same way: start from the exported one-leaf
artifact, change or add one field in a separate copy, and check that the process rejects it.

A leaf coordinate outside the root (`hi[1] = 2.0`), saved as `/tmp/torchlean-escaped.json`:

```terminal
scripts/lake.sh exe verify -- abcrown-leaf /tmp/torchlean-escaped.json
```

A wrong bookkeeping field with the arithmetic unchanged (`witness_margin = 5.0` where the margin is
`1.0`), saved as `/tmp/torchlean-margin.json`:

```terminal
scripts/lake.sh exe verify -- abcrown-leaf /tmp/torchlean-margin.json
```

A witness past the end of the bound vector (`witness_idx = 3` in a one-element `lb`), saved as
`/tmp/torchlean-idx.json`:

```terminal
scripts/lake.sh exe verify -- abcrown-leaf /tmp/torchlean-idx.json
```

The diagnostics distinguish containment, prune and margin failures. With a `witness_margin` present,
an out-of-range index also leaves no margin to recompute, so that edit fails two checks. Before
raising an error, the CLI prints the leaf counts, so the caller gets both a failing exit status and
a location to inspect.

The inflated margin shows what a redundant field is good for. The lower bound still exceeds its
threshold, but the recorded subtraction disagrees with the arrays, so the checker detects an
inconsistent artifact without asserting that the network is unsafe.

In a script, a nonzero status means that the requested artifact check failed, and the diagnostic
identifies the field. A rejection by the exporter or the checker identifies inconsistent or
insufficient artifact data. It isn't a counterexample to the network property.

# Neural Lyapunov Controllers

The leaf workflow exports and checks terminal-domain data. The Lyapunov workflow adds training and
bound propagation, all in Lean. Following {Informal.citet neurallyapunov2019}[], it learns a
Lyapunov function and a controller together and then seeks a certificate for the pair.

The controller's output is an action that changes the system's next state, and a candidate Lyapunov
function assigns a scalar value to each state. Decay is expressed by comparing that value with its
derivative along the dynamics. The network may represent the controller, the candidate function or
both, but the required inequality concerns the closed-loop system assembled from them.

The structure of the argument is the one used for classifier robustness: a universal statement over
a region reduces to the signs of sound bounds. A classifier needs a score difference to stay
positive, while a Lyapunov argument needs positivity and decrease conditions, together with the
other hypotheses of the stability result being used. Once the bounds are available the sign
calculation is short. Establishing what the bounds refer to is the harder part.

The {src "TorchLeanExamples/Verification/Lyapunov/AllInLean.lean"}[
`twostage-torchlean-cegis-van`] workflow performs initialization, sampled training, PGD-style
candidate search, refinement and the final bound check in Lean, with no external first stage:

```terminal
scripts/lake.sh exe verify -- twostage-torchlean-cegis-van
```

Completing the workflow doesn't by itself establish the Lyapunov conditions. What follows depends on
what the computed bounds prove about the penalty.

The objective adds two ReLU hinge penalties, one for the lower bound on the Lyapunov value and one
for its required decrease along the dynamics. Each penalty is the positive part of a constraint
violation. Over the reals, their nonnegative sum is zero exactly when both encoded inequalities hold
at that point. Establishing those conditions throughout a box therefore needs a sound upper bound of
zero on the real penalty, and a rounded zero needs an arithmetic argument as well. A lower endpoint
near zero can't establish the condition: the useful bound controls the upper endpoint throughout the
region.

The reports keep sampled training and search losses apart from bounds on the whole box. The lowered
IR node count describes the operation graph, while tensor shapes determine how many scalar weights
those operations use. The final IBP and CROWN intervals concern the scalar penalty over the selected
box {Informal.citep gowal2018}[]{Informal.citep crown2018}[]. An upper bound above zero leaves the
encoded condition unresolved, and it doesn't provide a violating point.

Each `[stage2]` line of the log reports the penalty at the state that round's PGD search found. That
state is a candidate. It becomes evidence of a violated condition only after the intended property
is evaluated with the required semantics and the violation confirmed. A positive value there doesn't
explain the upper bound on other states, and it isn't a statement about trajectories of the
dynamical system.

Comparing verifier bounds requires a fixed model, parameters, input region and scalar semantics,
because changing the network changes the function whose maximum is bounded. Even for a fixed
function, an upper bound doesn't reveal its own looseness, and a matching lower estimate of the
maximum measures that gap. Branching and refined relaxations, as in α,β-CROWN
{Informal.citep betacrown2021}[], can improve inconclusive bounds, and `auto_LiRPA`
{Informal.citep autolirpa2020}[] propagates bounds through more general graphs. A semantic claim
still requires the checker-to-model theorem and its arithmetic assumptions.

# Coordinate Selection In The Lowered Graph

In stage two, the loss reads coordinates out of the state vector (`x₁` and `x₂` for the van der Pol
dynamics) with `Op.indexAt` through `Ops.apply`. The lowering in
{src "TorchLean/NN/IR/Record.lean"}[`IR/Record.lean`] handles `indexAt` along any valid axis, with
the `Fin` index fixed when the graph is constructed. Selection emits a native slice of length one
along that axis, followed by a reshape that removes the singleton dimension.

The graph copies the selected entries, preserving their floating-point words, including NaNs,
infinities and signed zeros (`Op.rule?_slice`, `Tensor.slice_apply`). Interval propagation applies
the slice to both endpoints of its input's box, and when that box encloses the input's value, the
result encloses the slice's value (`Op.ibp?_encloses`). The backward CROWN rule `Op.affineRule` in
{src "TorchLean/Verify/CROWN/Op/ExecCROWN.lean"}[`Op/ExecCROWN.lean`] writes the coefficient of a
slice along any axes with any steps back to the source positions it reads, with zero at the other
positions (`Op.sliceBackward?`, `Tensor.sliceBackward` on both endpoints). The rule is sound
(`Op.affineRule_sound`) because `Tensor.sliceBackward` is the adjoint of the slice
(`Tensor.inner_slice`). The forward α-CROWN step gives a slice the constant forms of its interval
box, and at `ℝ` they enclose the slice's value whenever the box does (`Op.alphaRule?_encloses`).

`Op.gather` and `Op.scatter` take tensor-valued indices and are outside this lowering fragment. That
is a limit of the implemented translation and transfer rules, not a claim that indexed operations
can't be bounded.

# Lyapunov Certificates

A Lyapunov certificate `Cert` is a region and four numbers. Finite numbers alone imply nothing about
a real-valued dynamical system. What connects them is a proposition:

```lean (name := tsValidFor)
-- ValidFor is the proposition that these bounds enclose
-- these particular functions.
#check @Cert.ValidFor
-- Writing down the numbers and the region constructs
-- certificate data without proving validity.
#check @Cert.mk
```

```leanOutput tsValidFor (whitespace := lax)
@Cert.ValidFor : {α : Type} →
  [inst : Storage α] → [inst_1 : Context α] → {n : ℕ} → Cert α n → Candidate α n → Prop
```

```leanOutput tsValidFor (whitespace := lax)
@Cert.mk : {α : Type} →
  [inst : Storage α] → [inst_1 : Context α] → {n : ℕ} →
    Box α (Shape.dim n Shape.scalar) → α → α → α → α → Cert α n
```

`ValidFor cert lyap` states that the supplied Lyapunov value and orbital-derivative functions lie
within the certificate's bounds throughout the region. `Cert α n → Candidate α n → Prop` says that
`ValidFor` takes certificate data and a pair of functions and produces a proposition, which needs a
proof. The constructor `Cert.mk` takes the region and the four numbers and returns data of type
`Cert α n`. The types thus separate constructing bounds from proving that they apply to the supplied
functions, and a theorem must either prove `ValidFor` or keep it as a hypothesis.

For a concrete instance, take the one-dimensional candidate $`V(x)=x^2` on $`[1,2]`, with dynamics
$`x'=-x` and orbital derivative $`-2x^2`. `Cert` carries the numbers, and `Tensor.ofFn` builds the
corners of the region from the endpoint functions:

```lean (name := tsCertDefs)
-- Proposed ranges for x squared and minus twice x squared
-- on the interval [1, 2].
noncomputable def tsCert : Cert ℝ 1 :=
  { region :=
      { lo := Tensor.ofFn fun _ => 1
        hi := Tensor.ofFn fun _ => 2 }
    valueLower := 1
    valueUpper := 4
    derivativeLower := -8
    derivativeUpper := -2 }

noncomputable def tsLyap : Candidate ℝ 1 :=
  { value := fun x => (x.unstack 0).item ^ 2
    orbitalDerivative := fun x =>
      -2 * (x.unstack 0).item ^ 2 }
```

Here validity has a proof. The enclosure has two halves: on the region, `V` lies in $`[1,4]`, and
its orbital derivative lies in $`[-8,-2]`:

```lean (name := tsValidProof)
-- Prove both enclosure fields from membership in the stated
-- one-dimensional region.
theorem tsValid : tsCert.ValidFor tsLyap := by
  constructor
  -- The candidate value lies between its stored lower and
  -- upper bounds.
  · intro x hx
    have h := hx 0
    simp [Box.Contains, tsCert] at h
    obtain ⟨hLower, hUpper⟩ := h
    refine ⟨?_, ?_⟩
    · simp only [tsLyap, tsCert]
      nlinarith [sq_nonneg ((x.unstack 0).item)]
    · simp only [tsLyap, tsCert]
      nlinarith [hLower, hUpper]
  -- The supplied orbital derivative lies between its stored
  -- bounds as well.
  · intro x hx
    have h := hx 0
    simp [Box.Contains, tsCert] at h
    obtain ⟨hLower, hUpper⟩ := h
    constructor <;>
      simp only [tsLyap, tsCert] <;>
      nlinarith [sq_nonneg ((x.unstack 0).item)]
```

On the region $`1\le x\le2`, hence $`1\le x^2\le4` and $`-8\le-2x^2\le-2`. The supplied orbital
derivative is consistent with the dynamics $`x'=-x`: the derivative of $`V(x)=x^2` is $`2x`, and
$`(2x)(-x)=-2x^2`. `Candidate` stores the value and orbital-derivative functions independently, so a
controller application must establish that connection as well. The example proves sign and range
conditions on $`[1,2]`. It doesn't prove stability of an equilibrium or invariance of the region.

With validity proved, the sign conditions follow from the theorem that consumes it:

```lean (name := tsConditionsProof)
-- Combine the proved enclosures with the strict signs of
-- their endpoints.
theorem tsConditions :
    (∀ x, tsCert.region.Contains x →
      tsLyap.value x > 0) ∧
    (∀ x, tsCert.region.Contains x →
      tsLyap.orbitalDerivative x < 0) :=
  Cert.sign_conditions tsLyap tsCert tsValid
    (by norm_num [tsCert])
    (by norm_num [tsCert])
```

The two `norm_num` calls discharge the sign conditions on the numbers (`valueLower > 0` and
`derivativeUpper < 0`), the only obligations the numbers settle by themselves. Stated at $`n=1`
with its three hypotheses named, the theorem reads as follows, and the `example` compiles only if
`Cert.sign_conditions` has exactly this shape:

```lean (name := tsLyapThm)
-- State the same implication with validity and endpoint
-- signs as explicit hypotheses.
example (lyap : Candidate ℝ 1)
    (cert : Cert ℝ 1)
    (enclosure : cert.ValidFor lyap)
    (positiveValue : cert.valueLower > 0)
    (negativeDerivative : cert.derivativeUpper < 0) :
    (∀ x : Tensor ℝ [1], cert.region.Contains x →
        lyap.value x > 0) ∧
    (∀ x : Tensor ℝ [1], cert.region.Contains x →
        lyap.orbitalDerivative x < 0) :=
  Cert.sign_conditions lyap cert enclosure
    positiveValue negativeDerivative
```

The hypothesis `enclosure` supplies `ValidFor` on the region, and the other two compare real
certificate endpoints with zero. A theorem that keeps `ValidFor` as a hypothesis proves a
conditional sign result. It doesn't show that any computed bounds apply to the intended dynamical
system.

In a controller workflow the producer searches for a policy $`u_\theta` and a candidate $`V` aiming
at

$$`V(x)\geq 0,\qquad
\nabla V(x)\cdot f(x,u_\theta(x))
\leq-\alpha\|x\|^2.`

Exporting terminal boxes with positive numeric margins doesn't prove these inequalities. An
artifact that did would have to identify the model and a hash of its parameters, the state-space
root region, the exact dynamics and scalar semantics, every partition leaf, replayable bounds for
`V` and its Lie derivative, and the coverage and boundary conditions. TorchLean's IR-based checkers
show stronger replay patterns, but each command establishes only its own acceptance predicate, not
what the name of an external solver suggests.

# Reproducibility

A run record should let another person recover the claim and repeat the check. It contains the raw
producer dump, the normalized artifact, the exact commands and their outputs, and the source and
dependency revisions of the run. `example_raw_leaf_dump.json` exercises the exporter and checker.
Evaluating an external solver also requires its repository revision, Python and solver environment,
model checkpoint hash and property file.

The dtype, device, numerical settings, original input region and meaning of each output margin
belong in the record too. A lower-bound vector changes meaning when the model, the property or the
margin convention changes, and the leaf format doesn't identify all of those inputs, so a record
outside the artifact must. Reproducing the numbers still leaves the semantic proof obligations
listed in *Guarantees And Open Obligations*.

# Guarantees And Open Obligations

The leaf workflow checks that exported data satisfy its structural contract. Its limits are:

- *Bounded coverage checking.* The endpoint-grid check rejects missing regions, as in the wide-root
  and hole examples. It refuses grids with more than one million cells.
- *No replay.* The lower bounds are read, not recomputed against the network.
- *No soundness lemma for the predicates.* `Box.isSubbox` and `isThresholdRefuted` in
  {src "TorchLean/Verify/Tensor.lean"}[`Verify/Tensor.lean`] are `Bool` functions with no theorem
  tying them to a `Prop`-level statement about box inclusion or margin refutation. The
  endpoint-grid coverage check likewise has no theorem connecting acceptance to set-theoretic
  coverage. The local predicates compute the stated comparisons, and
  {ref "certificates"}[*Verification Certificates*] tests them on both sides of every boundary, but
  no proof covers them.

The Lyapunov runner computes bounds on a graph lowered from the trained TorchLean program. A
completed controller argument needs an upper bound establishing the penalty condition, coverage of
the intended region, and proofs connecting the selected checker and arithmetic to the Lyapunov
hypotheses.

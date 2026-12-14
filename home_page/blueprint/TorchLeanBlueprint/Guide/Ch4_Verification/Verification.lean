import VersoManual
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.NN.IR.Builder
import TorchLean.Verify.Certificate.CROWNNode
import TorchLean.Verify.Certificate.FiniteArtifact.Semantics
-- The shape contract of the matrix product examples below.
import TorchLean.NN.IR.OpContracts
-- The bound theorems quoted below: the IBP certificate, the rounded interval pass, the forward
-- α-CROWN pass and the backward CROWN queries on graphs of registered operators.
import TorchLean.Verify.CROWN.Op.Certify
import TorchLean.Verify.CROWN.Op.Alpha
import TorchLean.Verify.CROWN.Op.BackwardRun
import TorchLean.Verify.CROWN.Op.CertSoundness
-- The worked two-layer example below writes its input corners as tensor literals.
import TorchLean.Tensor.Literal
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Session.Random

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The theorems quoted in this chapter live in deep namespaces, and Verso keeps displayed
-- code narrow enough to read in a sidebar. Opening the namespaces here lets every `#check`
-- below fit on one line without losing any information: a printed signature always spells
-- out the fully qualified name of everything it mentions.
open TorchLean.CROWN.Op
open TorchLean.Certificate
open TorchLean.CROWN.Graph (EnclosesAtInput)

-- The soundness statements printed below are wider than the 100 columns this file allows, so their
-- expected output is rewrapped by hand and the blocks ask for `whitespace := lax`, which compares
-- the text after collapsing runs of whitespace. The rendered page still shows Lean's own layout.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: the neural network verification problem, bound propagation and its theorems. -/

#doc (Manual) "Neural Network Verification" =>
%%%
tag := "verification"
%%%

For a network $`f_\theta`, an input region $`\mathcal X` and a property $`P` of its outputs, the
verification problem is to prove $`\forall x\in\mathcal X,\ P(f_\theta(x))`. The property we use
most is local classification robustness. Let $`f_\theta(x)` be the vector of logits (scores before
any probability normalization, possibly negative), let $`y` be the intended class, and let
$`\mathcal X` be a box around a reference input. The network is robust on $`\mathcal X` when

$$`\forall x\in\mathcal X,\quad\forall j\ne y,\qquad f_\theta(x)_y-f_\theta(x)_j>0.`

Each competitor $`j` contributes one pairwise statement, written with $`f` for $`f_\theta` and
$`X` for the region:

$$`\forall x\in X,\qquad f_y(x)-f_j(x)>0.`

A two-class model has one such inequality and a ten-class model has nine. Strict positivity rules
out ties, so the conclusion doesn't depend on how an implementation breaks them. Evaluating the
network at finitely many points of the region can't establish the statement. Small input changes can
alter a classifier's prediction, as {Informal.citet szegedy2014}[] showed, and a finite sample says
nothing about the points between its members. The model, the region and the property are all part of
the claim. A proof for one box says nothing about another, and a robust prediction can still be the
wrong label.

TorchLean proves such statements by bounding. A sound procedure computes, for each node of the
network's graph, a set containing that node's value at every input of the region, and the property
is read off the bounds at the output. We cover interval bound propagation (IBP), the linear
relaxations of CROWN {Informal.citep crown2018}[] with an α-CROWN forward pass and a backward pass,
input subdivision, and checkers for certificates computed outside Lean. Each procedure has a
soundness theorem about runs of the graph, with its own premises. A claim about a trained model also
needs a theorem that the graph denotes the model, and a claim about rounded execution needs a bound
relating the rounded run to the real semantics. The last section lists which evidence establishes
which part.

# From Output Bounds To Robustness

Suppose a sound bound procedure produces, for every `x` in the input box,

$$`f_y(x)\ge L_y,\qquad f_j(x)\le U_j.`

Then $`L_y-U_j>0` proves the pairwise class margin. A multiclass certificate repeats this for every
$`j\ne y`. The arithmetic is elementary. The substantive obligations are that:

- the bounds enclose the exact graph semantics
- the graph denotes the intended model
- the input box denotes the intended perturbation set
- any rounded or native execution is related to the exact graph.

For a rounded implementation with coordinate errors
$`\lvert f_i^{\mathrm{run}}(x)-f_i(x)\rvert\le\varepsilon_i`, the transferred margin is

$$`f_y^{run}(x)-f_j^{run}(x)
\ge L_y-U_j-\varepsilon_y-\varepsilon_j.`

The right-hand side must remain positive. Both error terms are subtracted because rounding can move
the two scores in opposite unfavorable directions (down for class $`y` and up for class $`j`), so a
small positive real margin may not survive rounding. A real CROWN theorem alone doesn't prove the
native binary32 claim. {ref "fp32-soundness"}[*Float32 Soundness*] and
{ref "runtime-approximation"}[*Runtime Approximation*] develop that step.

If the transferred lower bound is zero or negative, the proof attempt fails, but it hasn't produced
an input whose label changes. Finding such an input is a different result from failing to prove that
none exists.

# Example: A Trained Classifier

The `torchlean-mlp-workflow` example trains a `2 -> 8 -> 2` ReLU classifier: two input coordinates,
eight hidden units and two output scores. Its eight training examples are labelled by the sign of
the first coordinate, class zero for positive and class one for negative, and training uses one-hot
cross-entropy with SGD at learning rate `0.1`. Verification then fixes the trained parameters and
checks that class zero stays the top label on the L∞ ball of radius `0.10` around `[1.5, 0.0]`:

```
-- Keep the parameters produced by these 120 training steps.
let trained ← trainer.train dataset { steps := 120 }
-- Check that class zero stays strictly ahead throughout
-- the input box.
let report ← trained.verify center
  (radius := 0.10)
  (property := .topLabel 0)
report.printSummary
```

The call takes the center as a tensor and names the radius and property. Shapes use the public
notation (`[]` for a scalar tensor, `[n]` for a vector, `[m, n]` for a matrix), and graph nodes,
flat boxes and parameter stores stay internal.

The workflow runs with either CPU arithmetic mode:

```terminal
# Run the classifier workflow with its default CPU scalar
# backend.
scripts/lake.sh exe verify -- torchlean-mlp-workflow
# Repeat using the executable IEEE binary32 scalar model.
scripts/lake.sh exe verify -- torchlean-mlp-workflow --arithmetic ieee
```

A recorded run of either command printed these report lines, abridged here with the CROWN line
wrapped. The printed values coincide for the two modes, which doesn't establish that the backends
agree in general:

```terminal +output
avg_loss(on samples)=0.010122
prediction at center=[2.016916, -3.001449]
CROWN radius=0.100000 lower=[1.783266, -3.205473] upper=[2.228183, -2.795949]
  label=0 margin=4.579214 certified=true
```

The three lines report different things. The loss measures the fit to the eight training examples
and says nothing about the input region. The prediction is one forward evaluation at the center,
where `2.016916` beats `-3.001449`. The `lower` and `upper` arrays bound each score over the whole
region, and the margin compares the unfavorable pair: the lower bound `1.783266` of class zero and
the upper bound `-2.795949` of class one. Their difference is the reported margin `4.579214`
(`4.579215` from the printed digits), so
the pass reports `certified=true` for the requested box.

The region is the L∞ ball of radius `0.10` around the center: each coordinate moves independently by
at most the radius, which over the reals is `[1.4, 1.6] × [-0.1, 0.1]`. The representation and
rounding of its endpoints belong to the Float32 soundness obligations.

The reported margin subtracts the competitor's upper endpoint from class zero's lower endpoint and
moves the binary64 difference one value down, so it never exceeds the exact difference of the
endpoints. From the displayed values:

```lean (name := marginEval)
-- Use the unfavorable endpoint for each of the two classes.
def certifiedLower : Float := 1.783266

def competitorUpper : Float := -2.795949

-- Reconstruct the margin from the six-decimal values in the
-- report.
#eval certifiedLower - competitorUpper
```

```leanOutput marginEval
4.579215
```

The `certified` flag compares the two endpoints exactly. The printed endpoints are rounded to six
decimals, so this subtraction checks the displayed arithmetic, not the internal margin.

Reading `certified=true` as a theorem about the trained model takes three arguments: the lowered
graph denotes the model, the propagated boxes contain the graph's outputs throughout the region,
and, for native binary32 execution, the rounded outputs stay within a stated distance of those
semantic values. The split also locates the effect of a change. A change to lowering affects the
first argument, a new CROWN activation the second, and a claim about execution on a GPU needs the
third in addition to the real-valued theorem.

# Graph Semantics

The verifier lowers a model to a graph of registered operators (`TorchLean.IR.Graph`) and a payload
of its constants (`TorchLean.IR.Payload`), the fields `graph` and `payload` of
`TorchLean.IR.LoweredGraph`, and runs its bound passes on that graph. An interval or affine bound is
a statement about the runs of that graph and payload (`TorchLean.IR.Graph.run`) on the inputs of the
box, so a claim about a source model also needs a lowering theorem.

`TorchLean.IR.lowerForward` records a TorchLean program as a typed graph (`TorchLean.IR.OpGraph`)
and builds its operator graph. The second step is proved: the lowered graph runs as the recorded
graph ({src "TorchLean/NN/IR/Lowering.lean"}[`TorchLean.IR.lowerForward_eq_ok`]: on every input
the run succeeds with the typed graph's value at the output). No theorem relates the recorded graph
to the source program.

A smaller fact sits beside it. `TorchLean.IR.Graph.run_ports` proves that the values a successful
run computes at a node are at the ports the node declares (`TorchLean.IR.Node.outs`), so each has
its declared element sort and shape. Both statements are over an abstract scalar `Context`. Neither
says that a PyTorch module, CUDA kernel or vendor library agrees with the graph.

```lean (name := loweringThms)
-- The values a successful run computes at a node are at
-- the node's ports.
#check @TorchLean.IR.Graph.run_ports
```
```leanOutput loweringThms (whitespace := lax)
@TorchLean.IR.Graph.run_ports : ∀ {α : Type} [inst : TorchLean.Storage α] [inst_1 :
    TorchLean.Context α]
  [inst_2 : TorchLean.Op.Capabilities α] {g : TorchLean.IR.Graph} {payload : TorchLean.IR.Payload α}
  {inputs : List (TorchLean.ErasedValue α)} {values : Array (List (TorchLean.ErasedValue α))},
  g.run payload inputs = Except.ok values →
    ∀ {j : ℕ} {n : TorchLean.IR.Node} {vs : List (TorchLean.ErasedValue α)},
      (g.nodes TorchLean.IR.Node)[j]? = some n → values[j]? = some vs → List.map Sigma.fst vs =
          n.outs
```

A `#check` prints a declaration's type. It doesn't run the model or apply the theorem to the
classifier. For readers new to Lean: `∀` means "for every", `{...}` holds arguments Lean can usually
infer, `[...]` requests an instance such as the scalar operations `Context α`, and `P → Q` says that
a proof of `P` yields a proof of `Q`. A signature reads best as the objects, then the hypotheses,
then the conclusion. Here the one hypothesis is a successful run, and the conclusion concerns the
ports of the values at node `j`.

The theorem has no premise about the structural check `TorchLean.IR.Graph.check`. The evaluator
returns the values of a successful node at the ports the node declares
(`TorchLean.IR.Node.eval_ports`), whether or not the graph is well formed. Nor does the theorem
prove that the value table exists: a successful run is an assumption.

# Interval Bound Propagation

Interval bound propagation {Informal.citep gowal2018}[] assigns each node a box. For an affine layer

$$`y=Wx+b,\qquad x\in[\ell,u],`

the sign split of the weights gives

$$`\ell_y=W^+\ell+W^-u+b,\qquad
u_y=W^+u+W^-\ell+b,`

where $`W^+=\max(W,0)` and $`W^-=\min(W,0)`. Monotone activations transform endpoints: ReLU maps
$`[\ell,u]` to $`[\max(0,\ell),\max(0,u)]`. Elementwise multiplication needs all endpoint products.

For one weighted input, a nonnegative weight preserves the order of the endpoints and a nonpositive
weight reverses it. Splitting the weight into these two parts gives the two scalar inequalities
below, and summing them across a row gives the affine-layer rule.

```lean
/-- Every real number is the sum of its positive and
negative parts, written with `max` and `min` so that
both summands have a known sign. -/
theorem weight_eq_max_add_min (w : ℝ) :
    w = max w 0 + min w 0 := by
  rcases le_total w 0 with h | h
  · simp [max_eq_right h, min_eq_left h]
  · simp [max_eq_left h, min_eq_right h]

example (w x l u b : ℝ) (hl : l ≤ x) (hu : x ≤ u) :
    max w 0 * l + min w 0 * u + b ≤ w * x + b := by
  -- Positive weights use the lower input endpoint, and
  -- negative weights use the upper.
  have h1 : max w 0 * l ≤ max w 0 * x :=
    mul_le_mul_of_nonneg_left hl (le_max_right _ _)
  have h2 : min w 0 * u ≤ min w 0 * x :=
    mul_le_mul_of_nonpos_left hu (min_le_right _ _)
  calc max w 0 * l + min w 0 * u + b
      ≤ max w 0 * x + min w 0 * x + b := by
        linarith
    _ = w * x + b := by
        rw [← add_mul, ← weight_eq_max_add_min]

example (w x l u b : ℝ) (hl : l ≤ x) (hu : x ≤ u) :
    w * x + b ≤ max w 0 * u + min w 0 * l + b := by
  -- Reverse the endpoint choices to obtain an upper bound.
  have h1 : max w 0 * x ≤ max w 0 * u :=
    mul_le_mul_of_nonneg_left hu (le_max_right _ _)
  have h2 : min w 0 * x ≤ min w 0 * l :=
    mul_le_mul_of_nonpos_left hl (min_le_right _ _)
  calc w * x + b
      = max w 0 * x + min w 0 * x + b := by
        rw [← add_mul, ← weight_eq_max_add_min]
    _ ≤ max w 0 * u + min w 0 * l + b := by
        linarith
```

The graph proof applies local enclosure arguments like these at each node in topological order. Its
induction maintains enclosure for every earlier value, so a node can use the bounds on its parents.
Tensor dimensions, parameter lookup and missing values must also agree between the bound pass and
the semantic evaluator. With directed floating-point arithmetic there is one more obligation: the
rounded endpoints must stay on the enclosing side of the exact result.

## Soundness Theorems

The bound passes run on graphs of registered operators (`TorchLean.IR.Graph`). A lowered model's
graph is one (the field `graph` of `TorchLean.IR.LoweredGraph`), with its weights and biases as
constant nodes. The generic real soundness theorem is `Op.encloses_of_certFixpoint`. Its premises
are:

- exact local certificate consistency `CertFixpoint`
- exact local value consistency `EvalFixpoint`: the value table is a fixpoint of the graph's node
  evaluation
- seed boxes that enclose the graph inputs

From these premises the theorem concludes that each certificate box encloses the value of its node
in the table. The checker boxes input and constant nodes, the operators of kind `shared` in
`Op.intervalRule`, and tanh, sigmoid, sine and cosine. A node of another operator has no certified
box, so the theorem needs no assumption on the operators or on their order. The checker and the
executable pass pick an operator's transfer by its kind, read from its one entry in the rule table
`Op.intervalRule` together with the references its rule reads as constants.

`Op.certify` computes the certificate node by node, and on a sorted graph `Op.certFixpoint_certify`
proves that it satisfies `CertFixpoint`. `Op.evalFixpoint_iff_run` proves that a value table is a
fixpoint of the node evaluation exactly when it holds the outputs of a successful run, so the
enclosure holds in every successful real run whose graph inputs the seed boxes contain. Neither
`Op.encloses_of_certFixpoint` nor `Op.evalFixpoint_iff_run` has a sorting premise, since the
evaluation of a node reads only the nodes before it.

The executable pass `Op.runIBP` has its own theorem at every scalar with lawful endpoint operations.
`Op.Directed.encloses_of_run` requires `LawfulBoundOps` and `LawfulNonlinearBoundOps`, a real
payload holding the real value of each rounded constant (`RealPayload`), seed boxes that enclose the
graph inputs, and a successful real run. It concludes that every box the pass returns encloses the
flat value of its node in that run. There is no operator restriction: every operator the pass boxes
has a proved rule (`Op.Directed.supported_of_ibp?`). Both the reals and the rounded reals
`Rounded format` satisfy these scalar requirements.

Since the run supplies the real values, no equation at a node is assumed: the operators' own
semantics fix the coordinate maps, reductions, normalization formulas and convolutions that the
boxes must enclose. Supported rules include convolution, binary matrix multiplication, structural
operations and normalization, and the proof derives their intermediate enclosures by induction. An
operator without an interval rule, invalid shapes, missing constants and unavailable arithmetic
transfers can leave an entry as `none`, but the theorem establishes enclosure whenever a box is
returned.

Random operators carry their key as an attribute, and the pass bounds them by their range. Lemmas
in {src "TorchLean/NN/Random/Range.lean"}[`Random.Range`] prove that each uniform value lies in
$`[0,1)` and each mask value is zero or one, with keep probabilities zero and one giving the
corresponding constant masks. Agreement with a separate rounded or native random implementation
remains a question of numerical correspondence. Model lowering rejects runtime random draws, because
their keys count random calls, not IR nodes, and lowering must not silently substitute a different
mask. Dropout in evaluation mode is deterministic and draws no mask.

For a lowered model, `TorchLean.IR.lowerForward_eq_ok` identifies the lowered graph and payload with
those that `TorchLean.IR.OpGraph.toLoweredGraph` builds from the recorded typed graph, and
`TorchLean.IR.OpGraph.run_toLoweredGraph_ok` proves that the run of such a graph and payload
succeeds on every input tensor of the input shape. That discharges the successful-run premise of
these theorems for lowered models.

```lean (name := ibpThms)
-- Locally consistent real boxes enclose the values of
-- a fixpoint of the node evaluation.
#check @TorchLean.CROWN.Op.encloses_of_certFixpoint
-- The certificate the checker's step computes is locally
-- consistent on a sorted graph.
#check @TorchLean.CROWN.Op.certFixpoint_certify
-- The fixpoints are the outputs of the successful runs.
#check @TorchLean.CROWN.Op.evalFixpoint_iff_run
-- The executable interval pass at a lawful scalar.
#check @TorchLean.CROWN.Op.Directed.encloses_of_run
```
```leanOutput ibpThms (whitespace := lax)
encloses_of_certFixpoint : ∀ (G : TorchLean.IR.Graph) (P : TorchLean.IR.Payload ℝ)
  (seeds : ℕ → Option (TorchLean.CROWN.FlatBox ℝ)) (cert : Array (Option (TorchLean.CROWN.FlatBox
      ℝ)))
  (inputs : List (TorchLean.ErasedValue ℝ)) (values : Array (List (TorchLean.ErasedValue ℝ))),
  CertFixpoint G P seeds cert →
    EvalFixpoint G P inputs values →
      (∀ (id k : ℕ) (p : TorchLean.Port),
          (G.nodes TorchLean.IR.Node)[id]? = some (TorchLean.IR.Node.input k p) →
            ∀ (B : TorchLean.CROWN.FlatBox ℝ),
              seeds id = some B →
                ∀ (x : TorchLean.ErasedValue ℝ) (y : TorchLean.Port.Carrier ℝ p) (v :
                    TorchLean.CROWN.FlatTensor ℝ),
                  inputs[k]? = some x → p.read x = Except.ok y → flatOf ⟨p, y⟩ = some v →
                      Directed.Encloses B v) →
        ∀ id < (G.nodes TorchLean.IR.Node).size,
          ∀ (B : TorchLean.CROWN.FlatBox ℝ) (v : TorchLean.CROWN.FlatTensor ℝ),
            cert[id]! = some B → runValue? values id = some v → Directed.Encloses B v
```
```leanOutput ibpThms (whitespace := lax)
@certFixpoint_certify : ∀ {G : TorchLean.IR.Graph} {P : TorchLean.IR.Payload ℝ}
  {seeds : ℕ → Option (TorchLean.CROWN.FlatBox ℝ)}, G.TopologicallySorted → CertFixpoint G P seeds
      (certify G P seeds)
```
```leanOutput ibpThms (whitespace := lax)
@evalFixpoint_iff_run : ∀ {α : Type} [inst : TorchLean.Storage α] [inst_1 : TorchLean.Context α]
  [inst_2 : TorchLean.Op.Capabilities α] {G : TorchLean.IR.Graph} {P : TorchLean.IR.Payload α}
  {inputs : List (TorchLean.ErasedValue α)} {values : Array (List (TorchLean.ErasedValue α))},
  EvalFixpoint G P inputs values ↔ G.run P inputs = Except.ok values
```
```leanOutput ibpThms (whitespace := lax)
@Directed.encloses_of_run : ∀ {α : Type} [inst : TorchLean.Storage α] [inst_1 : TorchLean.Context α]
  [inst_2 : TorchLean.CROWN.BoundOps α] [inst_3 : TorchLean.CROWN.LawfulBoundOps α]
  [inst_4 : TorchLean.CROWN.NonlinearBoundOps α] [TorchLean.CROWN.LawfulNonlinearBoundOps α] (G :
      TorchLean.IR.Graph)
  (P : TorchLean.IR.Payload α) (Pr : TorchLean.IR.Payload ℝ) (seeds : ℕ → Option
      (TorchLean.CROWN.FlatBox α))
  (inputs : List (TorchLean.ErasedValue ℝ)) (values : Array (List (TorchLean.ErasedValue ℝ))),
  Directed.RealPayload Pr P →
    (∀ (id k : ℕ) (p : TorchLean.Port),
        (G.nodes TorchLean.IR.Node)[id]? = some (TorchLean.IR.Node.input k p) →
          ∀ (B : TorchLean.CROWN.FlatBox α),
            seeds id = some B →
              ∀ (x : TorchLean.ErasedValue ℝ) (y : TorchLean.Port.Carrier ℝ p) (v :
                  TorchLean.CROWN.FlatTensor ℝ),
                inputs[k]? = some x → p.read x = Except.ok y → flatOf ⟨p, y⟩ = some v →
                    Directed.Encloses B v) →
      G.run Pr inputs = Except.ok values →
        ∀ id < (G.nodes TorchLean.IR.Node).size,
          ∀ (B : TorchLean.CROWN.FlatBox α) (v : TorchLean.CROWN.FlatTensor ℝ),
            (runIBP G P seeds)[id]! = some B → runValue? values id = some v → Directed.Encloses B v
```

Each premise is one piece of the graph induction. `CertFixpoint` says that the stored boxes follow
the checker's rules, `EvalFixpoint` says that the stored values follow the graph's node evaluation,
and the seed premise starts the induction by placing the actual input values inside the input
boxes. The conclusions assume both a box (`cert[id]! = some B`) and a value
(`runValue? values id = some v`) at the node. So the theorems justify every bound that is produced,
without promising that the pass produces every bound an application needs.

At `ℝ` the executable pass and the certificate are also related. On a graph whose every operator
has the same rule in the pass and in the checker (`SharedOnly`: kind `shared` or `unsupported` in
`Op.intervalRule`), `Op.runIBP_eq_certify` proves that the pass computes the certificate, so the
certificate theorems apply to its table with no second arithmetic argument.

## Example: Dependency Loss

A sound box can still be too wide to prove the property. We measure the excess width on a graph
whose exact range we can compute by hand.

Consider the map $`x\mapsto (x_0+x_1)-(x_0-x_1)`, written as two affine layers. The composition is
exactly $`2x_1`, so on the unit box $`[-1,1]^2` the exact output range is $`[-2,2]`. The bound
passes work on graphs, not on layer combinators, so we write the graph out node by node with the
graph builder (`TorchLean.IR.Graph.Builder`) and keep the weights in a payload
(`TorchLean.IR.Payload`), keyed by the constant nodes that read them:

```lean
/-- Two affine layers computing `(x₀+x₁) - (x₀-x₁)`.
Node 3 produces both intermediate coordinates, and node 6
subtracts them. Nodes 1, 2, 4 and 5 hold the weights and
biases. -/
def depGraph : Except String TorchLean.IR.Graph :=
  let (b, x) :=
    ({} : TorchLean.IR.Graph.Builder).input 0 (.value [2])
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

/-- The input region: the unit box in the sup norm. -/
def depBox : TorchLean.CROWN.FlatBox Float :=
  ⟨2, [-1.0, -1.0], [1.0, 1.0]⟩

/-- The weights and biases of the two layers. -/
def depW1 : TorchLean.Tensor Float [2, 2] :=
  [[1.0, 1.0], [1.0, -1.0]]
def depB1 : TorchLean.Tensor Float [2] := [0.0, 0.0]
def depW2 : TorchLean.Tensor Float [1, 2] :=
  [[1.0, -1.0]]
def depB2 : TorchLean.Tensor Float [1] := [0.0]

/-- The payload: the weights and biases at the constant
nodes that read them. -/
def depPayload : TorchLean.IR.Payload Float :=
  { const? := fun
      | 1 => some ⟨.value [2, 2], depW1⟩
      | 2 => some ⟨.value [2], depB1⟩
      | 4 => some ⟨.value [1, 2], depW2⟩
      | 5 => some ⟨.value [1], depB2⟩
      | _ => none }
```

Both passes read the graph with its payload, and the input box seeds the graph input
(`Op.inputSeeds`). We run interval propagation (`Op.runIBP`) and CROWN (`Op.outputBoxCROWN?`) and
print the box of the graph's one output, node 6:

```lean (name := depRun)
-- Propagate the unit box through the graph. Its one
-- output is node 6.
#eval do
  let g ← IO.ofExcept depGraph
  let boxes :=
    runIBP g depPayload (inputSeeds g [depBox])
  match TorchLean.CROWN.BoundRun.outputBox g boxes 0 with
  | .ok b =>
    IO.println
      s!"IBP   lo={b.box.lo.pretty} hi={b.box.hi.pretty}"
  | .error e => IO.println s!"IBP failed: {e}"
  match outputBoxCROWN? g depPayload depBox 0 with
  | .ok b =>
    IO.println
      s!"CROWN lo={b.box.lo.pretty} hi={b.box.hi.pretty}"
  | .error e => IO.println s!"CROWN failed: {e}"
```
```leanOutput depRun
IBP   lo=[-4.000000] hi=[4.000000]
CROWN lo=[-2.000000] hi=[2.000000]
```

The IBP box is twice the exact width. Its box for node 3 is $`[-2,2]\times[-2,2]`, and each
coordinate does range over $`[-2,2]`. A box can't record that the two coordinates are correlated:
when $`x_0+x_1` is at its maximum, $`x_0-x_1` is $`0`. The second layer subtracts them, and interval
subtraction assumes the worst case, the first at $`2` and the second at $`-2`, which no input
attains. This is dependency loss: each interval keeps a coordinate's range and loses its relation to
the others. Repeated across layers, the loss can make box propagation alone
{Informal.citep gowal2018}[] progressively looser as depth grows.

CROWN {Informal.citep crown2018}[] carries affine forms in the input instead of boxes. Its backward
pass sweeps the output's coefficients back through both layers, so the cancellation happens
symbolically before any interval is evaluated: $`1\cdot(x_0+x_1)-1\cdot(x_0-x_1)` becomes $`2x_1`,
and only then is the box substituted. The result is the exact range. That exactness is a property of
this graph, not of the method: the graph is purely affine, so the affine form is the function. An
unstable ReLU can introduce a strict relaxation, while stable ReLUs may remain exact, and how much
CROWN improves over IBP depends on the chosen affine bounds and the graph.

This affine map attains its extrema at corners of the box. We evaluate the same graph and payload at
the corners in `Float` with `TorchLean.IR.Graph.eval`:

```lean (name := depCorners)
/-- Evaluate `depGraph` at one input and read off the
single output coordinate. -/
def depEval (x : TorchLean.Tensor Float [2]) :
    Except String Float := do
  let g ← depGraph
  match ← g.eval depPayload [⟨.value [2], x⟩] with
  | [⟨⟨.value, [1]⟩, t⟩] =>
    pure (TorchLean.Tensor.getScalar t 0)
  | _ => throw "expected one vector of length one"

#eval do
  let corners : List (TorchLean.Tensor Float [2]) :=
    [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
  for x in corners do
    match depEval x with
    | .ok y => IO.println s!"corner value: {y}"
    | .error e => IO.println s!"failed: {e}"
```
```leanOutput depCorners
corner value: -2.000000
corner value: 2.000000
corner value: -2.000000
corner value: 2.000000
```

Both $`\pm 2` are attained, so the range is $`[-2,2]`. The CROWN box is tight here, and the extra
factor of two in the IBP box is over-approximation. Neither pass is wrong: soundness promises
containment, and a sound bound that is too wide fails to verify a network that is in fact robust.
Tighter bounds may cost more computation, and input subdivision trades computation for width while
keeping the local interval rules fixed.

## Tensor Shapes In Bound Propagation

The box representation stores one interval per scalar, while the graph records the shapes that
determine how those scalars interact. A matrix product multiplies the matrices on the final two
axes and broadcasts the leading axes. Vectors participate without a separate reshape:

```lean (name := boundMatmulShapes)
example :
    TorchLean.IR.inferMatmulOutShape
      [2, 3, 4, 5] [2, 3, 5, 6] =
        .ok [2, 3, 4, 6] := by decide

example :
    TorchLean.IR.inferMatmulOutShape
      [1, 4, 5] [2, 5, 6] = .ok [2, 4, 6] := by decide

example :
    TorchLean.IR.inferMatmulOutShape
      [5] [2, 5, 6] = .ok [2, 6] := by decide

example :
    TorchLean.IR.inferMatmulOutShape
      [5] [5] = .ok [] := by decide
```

The first example has six independent $`4\times5` by $`5\times6` products. In the second, one left
matrix is reused across two right matrices. In the third, one vector is multiplied by each right
matrix, and the fourth is a dot product with a scalar result. The runtime, the interval pass and the
backward pass use the same shape contract and coordinate maps. When broadcasting reuses an operand,
its gradient accumulates contributions from every use. In the
{src "TorchLean/Verify/CROWN/Op/RunValues.lean"}[runtime proof], `Op.flatOfSome_matmul` shows that
the flat value of a matrix product is the flat contraction of its operands' flat values over the
operator's layout.

For a binary product, the backward pass bounds each term by a McCormick plane of the two operand
boxes when the term's coefficient has one sign, and by the interval product of the boxes otherwise.
An operand that is a single point passes its coefficient exactly. The planes are relaxations, so
this rule can lose correlations that an exact affine transfer would retain.

Concatenation follows the selected dimension, with at least one parent and equal extents on every
other dimension. A parent can have an empty dimension:

```lean (name := boundConcatShape)
example : TorchLean.Op
    [.value [2, 1, 3], .value [2, 0, 3], .value [2, 2, 3]]
    [.value [2, 3, 3]] :=
  TorchLean.Op.cat (s := [2, 0, 3]) ⟨1, by decide⟩ [1, 0, 2]
```

Each of the two leading coordinates gets one slice from the first parent and two from the third,
and the middle parent contributes no entries. Appending whole flat buffers would mix those leading
coordinates. Instead the value, interval and affine transfers share one coordinate map, and the
backward pass uses it to split output coefficients among parent occurrences. If
$`y=\operatorname{cat}(x,x)` has coefficient slices $`u` and $`v`, both slices reach the same input,
giving coefficient $`u+v`, so repeated parent ids require accumulation.

The certificate checker places the boxes of the parents by the same layout (`Op.catLayout`), and the
certificate induction includes concatenation. In the
{src "TorchLean/Verify/CROWN/Op/RunValues.lean"}[runtime proof] we also show that the flat value of
`Tensor.cat` along any valid dimension is the checked flat concatenation of the flat values of its
inputs over this layout (`Op.flat_cat`).

For LayerNorm on `[2, 2, 2]`, the verifier normalizes the last axis, which gives four independent
rows of two coordinates. If the rows hold $`0,1`, $`2,3`, $`4,5` and $`6,7`, their means are
$`0.5`, $`2.5`, $`4.5` and $`6.5`. Normalizing all eight coordinates together would give mean
$`3.5` and change every output, so the scale and bias have the last axis's shape `[2]`. An empty
batch such as `[0, 2, 2]` gives the empty box, and otherwise the last axis must hold at least one
coordinate.

Softmax value bounds also follow the selected axis. On `[2, 3, 1]`, axes zero and one use the
conservative range $`[0,1]` for each coordinate. Axis two has one entry per softmax row, so its
range is $`[1,1]`. These value rules don't require a directed implementation of the exponential.

Convolution transfers share the IR's validation of channels, groups, stride, dilation and
asymmetric padding. Any leading batch shape is retained, and each batch coordinate is evaluated
independently. A convolution node in any layout is bounded in PyTorch's layout: its input box and
kernel are permuted into the order of the positions of its dimension numbers, and the result is
permuted back (`Op.permuteBox?`, `Tensor.convBias_atPositions`). In PyTorch's layout the kernel
reads `(outC, inC / groups, k...)`, keeping for each output channel the input channels of its group.
The backward pass sends coefficients through a convolution by the transposed convolution over the
same configuration, so it never forms the dense matrix of the convolution, which can be much larger
than the kernel tensor.

A convolution is an affine map of its input. Its linear part is the continuous linear map
`Tensor.convCLM` in {src "TorchLean/NN/Op/Conv.lean"}[the convolution operator], whose adjoint is
the input gradient (`Tensor.inner_conv_eq_inner_convBackwardInput`), for grouped channels,
dilation, asymmetric padding and any layout. At any geometry, valid or not, the real convolution
`Tensor.convWith` in the left fold is the bilinear map `Tensor.convWithCLM`, and the derivative of
`Conv.forwardWith` in its input sends a variation to the same convolution of it with zero bias
(`Conv.fderiv_forwardWith_input`). On flat tensors the linear part is the matrix
`Conv.linearMatrix`: applied to the flattened input, plus the broadcast bias, it gives the
flattened `Conv.forwardWith` over real tensors at any geometry and batch extent
(`Conv.contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith` in
{src "TorchLean/Verify/CROWN/Conv/Affine.lean"}[the convolution matrix proof]).

The interval pass sums the kernel contributions with directed products and additions, without
constructing a matrix. Its real enclosure theorem,
`IBP.conv_sound_forwardWith` in {src "TorchLean/Verify/CROWN/FlatBox/Conv.lean"}[the directed
convolution proof], says that at any geometry, valid or not, the box contains `Conv.forwardWith`
with the entry of the left fold, the real convolution `Tensor.convWith` plus the broadcast bias. At
a valid geometry that is `Conv.forward`, the forward value of `Op.conv` in PyTorch's layout
(`IBP.conv_sound`). Graph execution checks the configuration. On graphs of registered operators,
`Op.Directed.encloses_conv` proves that the interval box of `Op.conv` encloses its forward value at
the real values of the kernel and bias, at every lawful scalar and so at `ℝ`, on an input whose
flattening the input box encloses. Its proof goes through `Op.conv?_of_channelsFirstConvBox?` in
{src "TorchLean/Verify/CROWN/Op/Conv.lean"}[the operator proof], which identifies the operator's
box in PyTorch's layout with the box of the convolution proofs, and through
`Op.Directed.permuteBox?_encloses` for the permutations. Convolution is included in the real
certificate induction and in `Op.Directed.encloses_of_run`. A claim about rounded execution still
needs its numerical correspondence.

Each elementwise interval map in `CROWN.IBP` preserves arbitrary tensor shapes (scalars and empty
tensors included). That extends where the same scalar formulas apply but doesn't change their
arithmetic hypotheses. For a theorem about a complete graph, both the executable operator contract
and the theorem's premises have to match the graph in use.

## Input Subdivision

Another general option is to partition an input box and evaluate the same graph on every piece.
`TorchLean.CROWN.Graph.Refinement.bound enclose box splitBudget` does this for any enclosure
procedure `enclose` without changing any layer transfer, so with interval bound propagation it
applies to any graph IBP supports, mixed architectures included. For example, splitting $`[-1,1]`
at zero tightens the ordinary interval bound on $`\max(x,0)+\max(-x,0)` from approximately $`[0,2]`
to $`[0,1]`.

The budget counts total splits, so budget $`b` makes at most $`2b+1` IBP calls. Both children must
produce bounds (a failed branch keeps the parent result). Their results are combined by a hull and
then intersected with the parent bound. The children share the split boundary, so every original
input is covered, the cut included. Adjacent floating-point endpoints with no interior midpoint stay
unsplit.

Subdivision can reduce dependency loss across layers, but it doesn't always help: a linear transfer
may already be tight, and an input-independent activation range may stay broad.
`TorchLean.CROWN.Graph.Refinement.splitAt_covers` proves that each split covers every input
comparable with the cut, which over `ℝ` is every input. Sound output bounds still depend on the
underlying transfers, so subdivision doesn't establish soundness for rounded LayerNorm or any other
operation whose transfer lacks it.

Artifact replay can opt in with
`TorchLean.Certificate.IBP.check G P inputs output path (refinement := some (k, splitBudget))`,
which subdivides the box of graph input `k` of the graph of registered operators `G` (by default
the check doesn't subdivide). This refinement is an option of the graph-level checker, separate from
the trainer API.

# CROWN And α-CROWN

CROWN {Informal.citep crown2018}[] propagates affine lower and upper forms, not only boxes. Bounding
a network by a convex outer approximation and optimizing inside it predates CROWN
{Informal.citep wongkolter2018}[], while CROWN obtains its bounds with a backward pass. At an
unstable ReLU with $`\ell<0<u`, the secant upper relaxation is

$$`\operatorname{ReLU}(z)
\le \frac{u}{u-\ell}(z-\ell),`

and a lower relaxation may use any slope $`\alpha` in a valid range. α-CROWN optimizes these slopes.
α,β-CROWN {Informal.citep betacrown2021}[] also records branch phases: an active branch uses
$`z\ge 0` and an inactive branch $`z\le 0`. Splitting on a phase can tighten the relaxation at the
cost of more bound passes.

TorchLean proves its CROWN passes sound on graphs of registered operators.

## The Forward Pass

The forward pass `Op.alphaStep?` builds affine lower and upper forms in the input node by node: the
identity at the designated input, constants, detach, a linear layer with constant weight and bias,
ReLU with α slopes or with phases, a sum over any axes by its 0/1 fiber matrix, and reshape. Matrix
products and custom operators get no bounds, and every other operator gets the constant forms of its
own interval box. At `ℝ`, `Op.Alpha.encloses_of_run` proves that every bound of a table whose
present entries the step replays encloses, at the input point, the flat value of its node in a
successful real run. It assumes that the interval table encloses the run and that the designated
input node holds the point. It needs no premise on the slopes: the step refuses a ReLU node's slopes
unless they are a vector of its box's width in $`[0,1]` (`ReLU.slopes?`), and the phased step
rejects phase choices inconsistent with the current IBP interval. `Op.runAlphaCROWN_encloses` covers
the table of the executable forward pass `Op.runAlphaCROWN`, which takes the default slopes and the
phases the intervals force.

`Op.Alpha.encloses_of_run` holds for any supplied phases, because a phase reaches a ReLU's
relaxation only when it agrees with the interval of the ReLU's input. To assume a phase for an
unstable ReLU, a theorem would also have to restrict the input domain to that branch.

The executable `Op.outputBoxAlphaCROWN?` seeds IBP with the requested input box, and
`Op.runAlphaCROWN` takes those intervals, infers every ReLU phase they already force, and runs the
forward pass with them. Unstable phases stay unsplit and use the default α relaxation. Both
reassociate affine coefficients in the scalar's own arithmetic, so they ask for an ordered field
with the evidence `LawfulContext α` that its context computes exactly. A rounded scalar has no such
evidence: affine coefficients rounded to nearest aren't enclosures of the exact-real ones, and the
backward pass `Op.outputBoxCROWN?` is the one to run there. Neither path performs the
branch-and-bound search of the external α,β-CROWN optimizer.

## The Backward Pass

CROWN's backward pass bounds a linear objective of one node by affine forms in the input. It sweeps
interval coefficients from the objective's node to the input, rounding outward, and bounds the
coefficient of a node without a coefficient rule by that node's interval box. The backward theorems
start from a successful real run: `Op.graphPoint_of_run` builds their real point from it, and
`Op.equation_of_run` gives every operator node its real equation. At a convolution with constant
kernel and bias, the backward pass applies the transposed convolution rounded outward, which
encloses the real adjoint (`Op.convBackward?_sound`). Structural operations use the same coordinate
maps in both directions.

At a scalar with lawful endpoint operations, `BoundRun.outputBox_encloses_of_run` proves that a
successful CROWN output box encloses the output of a successful real run, when the payload holds the
reals of the rounded constants and the input box encloses graph input `0`.
`Op.backwardObjectiveBox?_of_run` in
{src "TorchLean/Verify/CROWN/Op/BackwardRun.lean"}[`BackwardRun`] is the same statement for an
objective query. It connects interval propagation, directed backward propagation and final interval
evaluation. Its interval table is an `Op.IntervalTable`, built from the input box by IBP
(`Op.IntervalTable.ibp`) or by full CROWN over such a table (`Op.IntervalTable.crown`), whose boxes
enclose the run (`Op.IntervalTable.Built.encloses`). It requires an objective of the output's width
and an input box enclosing graph input `0`, and every successful `.ok` query contains the real
objective. No intermediate enclosure or node equation is assumed. Full CROWN meets each node's
interval box with its affine bounds on the input box, and `Op.crownBoxes_encloses` and
`Op.runCROWN_encloses` prove that its boxes and affine bounds enclose the run as well.

The forward theorem and the backward theorems take the interval table as an assumption about the
run: its boxes enclose the run's flat values. `Op.Directed.encloses_of_run` and
`Op.runIBP_encloses` prove that assumption for the boxes of `Op.runIBP`, and
`Op.IntervalTable.Built.encloses` for every `Op.IntervalTable`.

```lean (name := crownThms)
-- Every replayed α-CROWN bound encloses the run at the
-- input point.
#check @TorchLean.CROWN.Op.Alpha.encloses_of_run
-- The same for the table of the executable forward pass.
#check @TorchLean.CROWN.Op.runAlphaCROWN_encloses
-- A successful CROWN output box encloses the real output.
#check @TorchLean.CROWN.BoundRun.outputBox_encloses_of_run
```
```leanOutput crownThms (whitespace := lax)
Alpha.encloses_of_run : ∀ (G : TorchLean.IR.Graph) (P : TorchLean.IR.Payload ℝ)
  (ibp : Array (Option (TorchLean.CROWN.FlatBox ℝ))) (alpha : Array (Option
      (TorchLean.CROWN.FlatTensor ℝ)))
  (phases : Array (Option (Array TorchLean.CROWN.ReLU.Phase)))
  (cert : Array (Option (TorchLean.CROWN.FlatAffineBounds ℝ))) (ctx : TorchLean.CROWN.AffineContext)
  (x : TorchLean.Tensor ℝ [ctx.inputDim]) (inputs : List (TorchLean.ErasedValue ℝ))
  (values : Array (List (TorchLean.ErasedValue ℝ))),
  (∀ (id : ℕ) (b : TorchLean.CROWN.FlatAffineBounds ℝ),
      id < (G.nodes TorchLean.IR.Node).size →
        cert[id]! = some b → alphaStep? G P ibp alpha phases cert ctx id = some b) →
    (∀ (id : ℕ) (B : TorchLean.CROWN.FlatBox ℝ) (v : TorchLean.CROWN.FlatTensor ℝ),
        ibp[id]?.join = some B → runValue? values id = some v → Directed.Encloses B v) →
      (∀ (k : ℕ) (p : TorchLean.Port) (v : TorchLean.CROWN.FlatTensor ℝ),
          (G.nodes TorchLean.IR.Node)[ctx.inputId]? = some (TorchLean.IR.Node.input k p) →
            runValue? values ctx.inputId = some v →
              ∃ (h : v.shape = ctx.inputDim), TorchLean.Tensor.castDim h v.tensor = x) →
        G.run P inputs = Except.ok values →
          ∀ id < (G.nodes TorchLean.IR.Node).size,
            ∀ (b : TorchLean.CROWN.FlatAffineBounds ℝ) (v : TorchLean.CROWN.FlatTensor ℝ),
              cert[id]! = some b → runValue? values id = some v → EnclosesAtInput ctx x b v
```
```leanOutput crownThms (whitespace := lax)
runAlphaCROWN_encloses : ∀ (G : TorchLean.IR.Graph) (P : TorchLean.IR.Payload ℝ) (ctx :
    TorchLean.CROWN.AffineContext)
  (ibp : Array (Option (TorchLean.CROWN.FlatBox ℝ))) (x : TorchLean.Tensor ℝ [ctx.inputDim])
  (inputs : List (TorchLean.ErasedValue ℝ)) (values : Array (List (TorchLean.ErasedValue ℝ))),
  (∀ (id : ℕ) (B : TorchLean.CROWN.FlatBox ℝ) (v : TorchLean.CROWN.FlatTensor ℝ),
      ibp[id]?.join = some B → runValue? values id = some v → Directed.Encloses B v) →
    (∀ (k : ℕ) (p : TorchLean.Port) (v : TorchLean.CROWN.FlatTensor ℝ),
        (G.nodes TorchLean.IR.Node)[ctx.inputId]? = some (TorchLean.IR.Node.input k p) →
          runValue? values ctx.inputId = some v →
            ∃ (h : v.shape = ctx.inputDim), TorchLean.Tensor.castDim h v.tensor = x) →
      G.run P inputs = Except.ok values →
        ∀ (id : ℕ) (b : TorchLean.CROWN.FlatAffineBounds ℝ) (v : TorchLean.CROWN.FlatTensor ℝ),
          (runAlphaCROWN G P ctx ibp)[id]! = some b → runValue? values id = some v → EnclosesAtInput
              ctx x b v
```
```leanOutput crownThms (whitespace := lax)
@TorchLean.CROWN.BoundRun.outputBox_encloses_of_run : ∀ {α : Type} [inst : TorchLean.Storage α]
  [inst_1 : TorchLean.Context α] [inst_2 : TorchLean.CROWN.BoundOps α] [inst_3 :
      TorchLean.CROWN.LawfulBoundOps α]
  {G : TorchLean.IR.Graph} {P : TorchLean.IR.Payload α} {Pr : TorchLean.IR.Payload ℝ}
  {inputs : List (TorchLean.ErasedValue ℝ)} {values : Array (List (TorchLean.ErasedValue ℝ))}
  [inst_4 : TorchLean.CROWN.NonlinearBoundOps α] [TorchLean.CROWN.LawfulNonlinearBoundOps α],
  G.run Pr inputs = Except.ok values →
    Directed.RealPayload Pr P →
      ∀ {xB : TorchLean.CROWN.FlatBox α},
        (∀ (x : TorchLean.ErasedValue ℝ), inputs[0]? = some x → ∃ t, flatOf x = some t ∧
            Directed.Encloses xB t) →
          ∀ {i out : ℕ} {ctx : TorchLean.CROWN.AffineContext},
            outputContext G xB i = Except.ok (out, ctx) →
              ∀ {t : TorchLean.CROWN.FlatTensor ℝ},
                runValue? values out = some t →
                  ∀ {result : TorchLean.CROWN.FlatBox α},
                    outputBoxCROWN? G P xB i = Except.ok result → Directed.Encloses result t
```

## Replaying CROWN Certificates In Binary32

The theorems above concern bound passes run inside Lean. A CROWN certificate computed elsewhere is
checked differently. The JSON node-certificate replay diagnostic `CROWNNode.replayDiagnostic` is an
`IO (Array String)` function. It parses finite decimal fields into FloatLib binary32, recomputes the
complete IBP trace from trusted inputs and parameters, replays each affine node from the affine data
it recomputed for the nodes before it, and lists every difference. A serialized interval may be
wider than the recomputed interval but may not move inward, and affine replay data must match
exactly at the binary32 level. When the certificate gives ReLU phases, the diagnostic also validates
their lengths, entries and consistency with IBP. The diagnostic is not a safety verdict. The verdict
`CROWNNode.check` decides with the exact rational check of the next section.

The shared JSON boundary validates input regions before replay begins. Endpoint boxes require
finite arrays of the declared dimension with `lo[i] <= hi[i]`, and center-radius boxes also require
a finite nonnegative radius. Incomplete or mixed schemas are rejected. Artifact formats that
prescribe endpoints, including the α,β-CROWN leaf format, request that exact schema and don't accept
the alternate center-radius notation.

`CROWNNode.replayAgrees` is the diagnostic's agreement test: one affine entry per node and no node
diagnostic, where each entry is compared with Lean's own replay table, computed node by node from
Lean's entries of the earlier nodes. Its theorem proves that agreement makes the certificate's
affine table the table of the exact FloatLib binary32 replay function of the diagnostic.

```lean (name := replayThms)
-- If the certificate agrees with the replay, its stored
-- affine table is the replay's table.
#check @CROWNNode.replayAgrees_spec
```
```leanOutput replayThms (whitespace := lax)
CROWNNode.replayAgrees_spec : ∀ (cert : CROWNNode) (trace : CROWNNode.Trace)
  (G : TorchLean.IR.Graph)
  (P :
    TorchLean.IR.Payload
      (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee (FloatFormat.Encoding.ieee.defaultBias 8)
        CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
        CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4))
  (authoritativeIbp :
    Array
      (Option
        (TorchLean.CROWN.FlatBox
          (ExecFloat.Binary 8 23 FloatFormat.Encoding.ieee
            (FloatFormat.Encoding.ieee.defaultBias 8)
            CROWNNode.nodeShapeMismatch._proof_1 CROWNNode.nodeShapeMismatch._proof_2
            CROWNNode.nodeShapeMismatch._proof_3 CROWNNode.nodeShapeMismatch._proof_4)))),
  cert.replayAgrees trace G P authoritativeIbp = true →
    cert.crown =
      tabulate (CROWNNode.replayStep G P authoritativeIbp cert trace)
        (G.nodes TorchLean.IR.Node).size
```

For any certificate, trace, graph, payload and interval table: *if the agreement test returns
`true`, then the affine table in the certificate is the table that the replay rule computes*. No
classifier margin appears in the statement. The arguments are:

:::table +header
*
  * Name in the signature
  * Meaning in the check
*
  * `cert`
  * The proposed certificate, including its affine table `cert.crown` and relaxation data.
*
  * `trace`
  * The certificate's IBP boxes, checked by containment, and its optional ReLU phases.
*
  * `G`
  * The graph of registered operators whose nodes the table describes.
*
  * `P`
  * The payload: the weights, biases, and other constants used by replay.
*
  * `authoritativeIbp`
  * The interval table given to the agreement test. The IO wrapper constructs it by rerunning IBP.
*
  * `replayStep ...`
  * The function that computes a node's affine bounds from the entries of the earlier nodes and the
    node index.
:::

The type `Array (Option (FlatBox (ExecFloat.Binary 8 23)))` has one slot per node, holding a box
(`some`) or no box (`none`). A `FlatBox` stores lower and upper vectors, here of FloatLib binary32
values with their rounding and exceptional values. A theorem about this table therefore concerns
those executable values, and a real-valued conclusion needs a further refinement argument.

`tabulate step n` is the table of `n` entries that `step` computes in node order, each from the
entries before it. So the equality gives the affine table the length of the graph's node array, and
at every valid node index the entry that `replayStep` computes from the replay's own entries of the
earlier nodes, never from the certificate's. The comparison is exact, so it rejects a changed affine
coefficient even when the decimal difference is small. Entries are optional, so the equality doesn't
assert that every node has a bound. The theorem turns an executable Boolean test into a Lean
proposition, and later proofs can use the equality without reasoning about the componentwise
comparisons again.

Two details matter when applying it. The theorem takes the interval trace as an argument, and the
name `authoritativeIbp` doesn't prove where that trace came from: the IO wrapper supplies the
recomputation. And the conclusion is the equality of tables only. The theorem doesn't restate the
box containment and shape checks that the agreement test also passes. A robustness conclusion would
further need a soundness argument that the replay rules enclose the network, bounds at the required
output, and a positive class margin.

In binary32 the replay rules need not enclose the network, because each sum, product and quotient
rounds to nearest. After the layers `h = x + 1` and `y = h + 2 ^ -24` at `x = -1`, where
`y = 2 ^ -24`, the replayed upper form of `y` is `x + 1`, which is `0` there, and
`CROWNNode.replayDiagnostic` reports no difference for a certificate holding that form.
`CROWNNode.check` rejects it, because `x + 1` lies below the exact transfer `x + 1 + 2 ^ -24`.

On the real side, `Op.Alpha.encloses_of_run` also takes a replay premise, but over real affine data
and the step at `ℝ`. The binary32 result can't be supplied as that premise on its own.

Two universal statements are involved here. Local replay checks every node of a finite graph.
Robustness concerns every input of a region, which contains infinitely many real points. The
transfer theorem connects them: each node's rule preserves an enclosure for an arbitrary input
satisfying the assumptions, and graph induction carries that fact to the output. No count of
checked entries replaces that argument.

## Exact Rational Checking Of CROWN Certificates

For a vector input followed by a chain of linear and ReLU layers there is a stronger decision,
`FiniteArtifact.isAccepted`. It reads a graph of registered operators, the binary32 weights and
biases among its payload constants, an input box, the affine entries and the requested output
inequalities. The graph must compute such a chain, with its nodes in any order that the graph check
accepts. Each linear layer is `Op.linear` on a weight constant, a bias constant and the previous
layer's output, each ReLU is `Op.relu` on that output, and the decoder follows the references to
find them. Every node must be one of these, and the graph's only output is the output of the chain,
at whatever node it sits. Each finite word has an exact rational value, so the decision can check
whether the supplied coefficients enclose a real computation without first replacing them with a
different certificate.

A two-layer calculation shows the rounding issue this check catches. Put two scalar linear layers
in sequence, each with weight $`a=1+2^{-23}` and zero bias. Their exact composed weight is

$$`a^2=1+2^{-22}+2^{-46}.`

Binary32 rounds that product to $`1+2^{-22}`. An affine upper bound with the rounded coefficient
agrees with binary32 replay but falls below the real output at a positive input. On this two-layer
graph, the decision rejects the output entry with the rounded coefficient and accepts the entry
rounded outward.

The decision follows the graph from its input. At each layer it computes an exact rational transfer
from the already checked parent bounds: the supplied lower affine form must lie below that transfer
throughout the input box, and the supplied upper form above it. It then checks every requested
output inequality using those supplied bounds. Strict and non-strict inequalities are separate
choices, so a zero margin can't satisfy a strict request.

`FiniteArtifact.isAccepted_graph_sound` connects the decision to the graph's evaluator `Graph.eval`,
using the exact real values of its decoded binary32 constants: for every real input inside the
decoded box, the graph evaluates successfully and all requested inequalities hold. The statement
also includes the actual artifact entry at the designated output. The decision reads the affine
entries at the input and at every linear operator and every ReLU of the chain, which are mandatory,
and the slope vector at every such ReLU, which is optional (without one it takes slope `1` where the
upper bound exceeds minus the lower bound and `0` elsewhere). It rejects a missing affine entry
there, a nonfinite value among the words it reads, empty input or output dimensions, an empty
collection of inequalities, and a query at a node other than the graph's output. Entries at the
other nodes, the constants among them, and the interval and phase fields aren't read.

The decision covers nonempty vector linear/ReLU chains in any node order, and the node-certificate
verdict `CROWNNode.check` decides with it (`CROWNNode.verdict_isAccepted_iff`).
`CROWNNode.replayDiagnostic` keeps only its local-consistency conclusion. The theorem concerns a
real computation, not a native floating-point run, so relating a LibTorch result to it still
requires an execution-error bound.

# Directed Rounding In The Bound Passes

The bound passes don't assume that every scalar type can evaluate every interval rule soundly.
`BoundOps` supplies executable lower and upper addition, subtraction and multiplication, and
`LawfulBoundOps` is the corresponding proof interface: it interprets each endpoint as a real number
and proves that the lower operation is below exact arithmetic and the upper operation above it. The
soundness lemmas require this second interface. `NonlinearBoundOps` supplies executable interval
transfers for operations such as division, square root, exponential, logarithm and layer
normalization, and the separate `LawfulNonlinearBoundOps` class proves that every returned interval
encloses the corresponding real operation. Sound entry points require this class. A transfer returns
`none` when the scalar backend has no finite implementation for that operation. These classes
specify directed endpoint operations and their scalar soundness laws, and they don't implement the
full IEEE interval-arithmetic standard.

A point interval already shows why the distinction matters. Both entries of $`x=(1,2^{-25})` are
exactly representable in binary32, but their real sum $`1+2^{-25}` rounds to $`1` under nearest
rounding. Using that rounded value as both endpoints would give $`[1,1]` and exclude the sum, so the
engine's reductions accumulate the lower sum rounding downward and the upper sum rounding upward. A
mean also encloses the coordinate count before division, since a large count need not be exactly
representable in the chosen format.

Average pooling uses the same directed mean for each window. Its count includes padded cells only
when `countIncludePad` is set, and otherwise counts the window cells inside the input. Input regions
round the center minus the radius downward and the center plus the radius upward. BatchNorm in
evaluation mode encloses the stabilized variance, square root, division, scale and bias separately:
its running statistics are fixed, but computing a normalization coefficient still involves rounding.
These executable transfers live in {src "TorchLean/Verify/CROWN/Op/Exec.lean"}[the interval pass],
and `Op.Directed.encloses_of_run` covers the pooling and normalization rules among them.

`ℝ` and `Rounded format` have lawful nonlinear instances, and the `Rounded format` proofs use its
exact-real floor and ceiling rounding theorems. For FloatLib binary32, the
{src "TorchLean/Verify/CROWN/BoundOps/Binary32.lean"}[executable interval adapter] instead checks
finite, ordered endpoints and uses certified rational interval kernels followed by outward binary32
rounding. These kernels, `NonlinearBoundOps.rational`, work for every format with an outward
rounding into `ℚ`, and one theorem, `NonlinearBoundOps.rational_encloses`, covers division,
exponential, logarithm, square root, sigmoid, tanh, sine and cosine. It reads an interval by exact
finite endpoint decoding and encloses every real member of the input interval, irrational inputs and
trigonometric extrema inside the interval included.

Exponential and logarithm return finite enclosures when their checks succeed. Invalid domains,
exceptional endpoints, reversed intervals and overflow can return `none`. Square root clamps the
negative part of an interval crossing zero (matching `Real.sqrt`), and sigmoid and tanh keep their
global codomain fallbacks. `layerNormAbsBound` returns `none`. These finite containment theorems
don't supply a global `LawfulBoundOps` instance for the IEEE carrier (which includes infinities and
NaNs), or an error bound for a native transcendental implementation. Host `Float` widens basic
binary64 arithmetic by one adjacent representable value, but it likewise has no global
`LawfulBoundOps` instance and makes no enclosure claim for the host transcendental library.

CROWN's output query `Op.outputBoxCROWN?` runs the backward pass at every scalar, rounding
coefficients and constants outward. Where a node has an IBP box but no coefficient rule, that box
bounds the active objective without sending coefficients to the node's parents. LayerNorm,
softmax and MSE loss take this fallback. ReLU takes CROWN's lines: the chord above, with its bias
rounded up, and below the line of CROWN's adaptive slope. Binary products use the McCormick planes
of *Tensor Shapes In Bound Propagation*. A few operators (such as gather, padding and custom
operators) end the sweep, and the query then
keeps the output's interval box, so finishing a CROWN pass doesn't guarantee a tighter result than
IBP. The {src "TorchLean/Verify/CROWN/Op/Backward.lean"}[backward theorems] cover coefficient
propagation, the box fallback and final interval evaluation at a supplied real point of the graph,
while `BoundRun.outputBox_encloses_of_run` and `Op.backwardObjectiveBox?_of_run` take that point
and the node equations from a successful real run. A returned result is sound under these premises,
but unsupported transfers can still prevent success. The α-CROWN relaxation of an unstable ReLU
belongs to the forward pass, which `Op.outputBoxAlphaCROWN?` runs only at an ordered field whose
context is exact (`LawfulContext α`). Relating these bounds to a separate native execution also
requires a runtime-approximation theorem.

# Floating-Point Models And Refinement

The proof float `Rounded format` is `NF binaryRadix (Model.fexpOf format) nearestEven`: a
rounded-real model with gradual underflow. Its exponent description has no upper bound, so it
doesn't model overflow, NaN, infinity or signed-zero payload behavior. FloatLib binary32 is the
executable bit-level model.

FloatLib's `ExecFloat.Binary.toReal_add_eq_roundAt` connects executable addition to the proof-level
rounding model under the explicit hypothesis that the result is finite. The multiplication theorem
`ExecFloat.Binary.toReal_mul_eq_roundAt` and the division and square-root bridges of
{src "TorchLean/Verify/Floats/IEEE754.lean"}[the finite bridge] carry their own finite-path
hypotheses. Layer and MLP theorems then propagate explicit error budgets. Neither layer is a theorem
about native hardware or a vendor reduction schedule.

The rounded-pass theorems likewise need `LawfulBoundOps` and `LawfulNonlinearBoundOps`, which the
FloatLib IEEE carrier doesn't supply globally. Choosing an IEEE scalar type therefore doesn't
discharge the floating-point refinement obligations.

# Certificates And Imported Artifacts

TorchLean checks several kinds of artifact, and each acceptance has a limited meaning.

A graph numerical certificate records source ranges, derived node ranges and a backend-plan audit.
`generateChecked` reconstructs this data, and `execute` performs a bit-level reference replay while
checking each intermediate tensor. A range transfer (`RangeTransfer`) is an executable function with
no semantic soundness field, so a proof-level error trace also requires a separately constructed
`RealEnclosure` (whose fields supply the real denotation and enclosure proof).
{ref "runtime-approximation"}[*Runtime Approximation*] describes the complete boundary.

`AbCROWNLeaf.check`, the checker for external α,β-CROWN leaf artifacts, validates the JSON schema,
finite ordered root and leaf boxes, dimensions, containment of each represented leaf in the root,
and the exported lower-bound witness relative to its threshold. It also checks root coverage using
the closed grid cut by leaf and root endpoints (returning an error above one million cells). This
executable check has no soundness theorem, and the relation of the lower bounds to the network
semantics remains an obligation of the producer.

The word "certificate" therefore covers three different things:

- a Lean term containing proof fields
- an artifact accepted by a structural or numerical checker
- an externally produced claim whose semantic validity is assumed.

Proof-carrying code in the sense of {Informal.citet necula1997}[] requires a sound checker for the
claimed property. Structural validation is useful without establishing that stronger property. The
evidence an artifact provides is fixed by the acceptance predicate of its checker, not by the
artifact's name.

{ref "certificates"}[*Verification Certificates*] runs the leaf checker, changes a witness so that
it must fail, and describes the stronger artifact that root-region soundness would need.

## Other Checkers

Several families in the verifier registry check different semantic objects:

- `ibp-cert` replays the interval bounds of a 3 → 4 → 2 ReLU MLP from a JSON certificate and
  accepts it only when the serialized bounds enclose the bounds Lean recomputes.
- `crown-query` reads a `crown_query_v1` document: an exact rational network of dense and ReLU
  layers, an input box, proposed ReLU α values and affine output inequalities. It recomputes the
  affine bounds with the CROWN transfers, and `Certificate.CROWNQuery.isTextAccepted_sound` proves
  that an accepted document's query holds for every real input of its box. The model is the decoded
  real model, not an ONNX file or a floating-point deployment.
- `camera-box3d-cert` checks a camera/3D-box artifact. Its checker, in
  {src "TorchLean/Verify/Camera.lean"}[`TorchLean.Camera`], comes with interval-operation
  soundness lemmas and `checkCert_sound`, connecting a successful pure check to the stated
  projection, positive-depth and image/bounding-box guards.
- `vnncomp-mnistfc` parses the supported VNN-COMP-style MNIST-FC suite and refutes each property
  with {src "TorchLean/Verify/VNNLib.lean"}[`TorchLean.VNNLib.Property.refutedBy`], from an IBP or
  CROWN output box or one CROWN objective per row. It supports that declared suite, not every
  VNN-LIB/ONNX benchmark.
- `torchlean-mlp-workflow` trains the classifier of *Example: A Trained Classifier* and then checks
  its robustness with CROWN.
- `twostage-torchlean-cegis-van` runs the all-in-Lean Lyapunov workflow of
  {ref "twostage"}[*Two-Stage Verification*], from initialization through the final bound check.

`scripts/lake.sh exe verify -- list` prints the full command inventory. A successful run
establishes the acceptance predicate or reported computation documented for that command, and the
commands' heterogeneous formats don't combine into one global verification theorem.

# The Trainer Verification API

`trainer.train` returns a snapshot of the trained parameters. Its `verify` operation uses that
snapshot and accepts a tensor center and named choices such as `radius`, `property` and
`algorithm`. A result obtained from `session.finish` has the same snapshot semantics: further
training or loading a checkpoint into the session doesn't change the model it verifies.

Import `TorchLean.Verify.Trainer` to use the `trained.verify` call of *Example: A Trained
Classifier*. The default method is `crown`, which runs directed CROWN, rounding coefficients and
constants outward, and `ibp` runs interval bound propagation for comparison. The α-CROWN forward
pass reassociates the scalar's own arithmetic, which needs an exact context the trainer doesn't ask
for, so `alphaCROWN` also runs directed CROWN and its report names `CROWN`. To inspect graph nodes
and intermediate bounds, import `TorchLean.Verify.CROWN.Arithmetic`.

This verifier belongs to the ordinary binary32 training path. A session opened with
`trainer.open (.cpu α)` keeps its chosen scalar in training and prediction but supplies no verifier,
so calling `verify` on its result reports that verification is unavailable. Choosing a wider
training format doesn't by itself supply bound arithmetic or soundness proofs for it.

## Comparison With `auto_LiRPA`

In PyTorch, `auto_LiRPA` {Informal.citep autolirpa2020}[] propagates bounds through a model. Its
wrapper takes the perturbation region along with the model input:

```
# Wrap the same model with an interface that propagates
# bounds.
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

model = BoundedModule(mlp, torch.empty_like(center))
# Each coordinate may vary by at most 0.10 around the
# center.
ptb = PerturbationLpNorm(norm=float("inf"), eps=0.10)
lb, ub = model.compute_bounds(
    x=(BoundedTensor(center, ptb),), method="alpha-CROWN")
# Compare class zero's lower bound with class one's upper
# bound.
print((lb[0, 0] - ub[0, 1]).item())
```

Both interfaces ask for bounds over the same kind of perturbation region and compare one class's
lower bound with another's upper bound. How the endpoints are computed depends on the bound method
and the arithmetic. In TorchLean, the real transfer theorems and the local certificate predicates
describe the evidence that justifies them. Applying those theorems to the Float report still
requires proofs about the produced data and the rounded arithmetic, which the next table records.

# Verification Guarantees

Each kind of evidence establishes one part of a verification claim:

:::table +header
*
  * Evidence
  * Established in current source
  * Not established by that evidence
*
  * `IR.lowerForward_eq_ok`
  * the lowered graph and the recorded typed graph agree
  * agreement with the source program or a native runtime
*
  * `Op.encloses_of_certFixpoint`
  * every box of an accepted real certificate encloses its node's value in a successful real run
    (`Op.evalFixpoint_iff_run`)
  * that the certificate has a box at every node, rounded scalars, or the JSON checkers
*
  * `Op.Directed.encloses_of_run`
  * every box `Op.runIBP` returns encloses its node's value in a successful real run, under the
    scalar laws, the real constants, and enclosed inputs
  * that every node returns a box, or that a native execution is that real run
*
  * `Op.backwardObjectiveBox?_of_run`
  * a successful objective query encloses its real value through backward propagation and final
    interval evaluation, under the scalar, run, and input hypotheses
  * total success, improved tightness over IBP, or native runtime equivalence
*
  * `Op.Alpha.encloses_of_run`
  * real α-CROWN enclosure at the input point for a replayed table with enclosing intervals
  * that a produced certificate replays the step
*
  * CROWN replay diagnostic reports no difference
  * artifact intervals contain the authoritative FloatLib binary32 IBP trace, and affine entries
    exactly match a sequential FloatLib binary32 replay
  * exact-real CROWN soundness
*
  * `CROWNNode.check` accepts
  * on a vector linear/ReLU chain with its decoded binary32 constants read as exact reals, the
    requested output inequalities hold for every real input of the box
    (`CROWNNode.verdict_isAccepted_iff`, `FiniteArtifact.isAccepted_graph_sound`)
  * a native floating-point run (graphs outside the fragment are rejected)
*
  * `abcrown-leaf` checker succeeds
  * represented boxes and witness fields pass structural/numeric checks
  * network-bound provenance, or soundness of the executable coverage check
*
  * numerical range check plus IEEE replay
  * stored trace and one reference execution pass executable checks
  * real semantic enclosure without `RealEnclosure`
*
  * FP32 approximation theorem
  * rounded-real output is within its stated budget
  * native IEEE behavior without finite refinement
:::

For a particular report, select the rows that refer to its graph, scalar type and checker. The last
column lists the further evidence needed before composing them into a claim about deployed
execution.

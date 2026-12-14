import VersoManual
import TorchLean.NN.Lipschitz.Network
import TorchLean.Verify.RuntimeApprox.NF.EndToEnd
-- The experiments narrow finite native inputs to binary32 and widen their results for display.
-- Import the scalar API directly, separately from the reduction proofs.
import FloatLib
-- The reduction-schedule section prints `SumResult.enclosure`, which lives with
-- the reduction-tree theorems rather than with the scalar operations.
import TorchLean.Verify.Floats.IEEE754.Reductions
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open FloatLib.Numerics
open FloatLib.Floats.Formats.Flocq
open TorchLean.Tensor
open TorchLean
-- Open the namespace containing the reduction theorems.
open IEEE754

-- Verso checks `leanOutput` blocks against the real compiler message. The graph theorem signatures
-- print wider than this file's 100-column limit, so those blocks ask
-- for `whitespace := lax`, which ignores where the expected text was wrapped. The
-- rendered page still shows the signature exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: tracking rounding error through a network. -/

#doc (Manual) "Rounding Error Analysis" =>
%%%
tag := "floating-point-literature"
file := "Rounding-Error-Analysis"
%%%

A rounding error in the first linear layer of a network becomes part of the input to the
activation and then to the next layer. Later operations may preserve, amplify or damp it while
introducing errors of their own, so a bound on each operation in isolation says little about the
output. The analysis on this page is forward error analysis in the classical sense: an
approximation relation between the exact real computation and the rounded one, an error
transformer for each operation, and a theorem that composes the transformers along the graph in
evaluation order.

FloatLib supplies the scalar facts ({ref "floats"}[the previous page]), and TorchLean's covered
tensor operations turn them into bounds on output tensors. Training adds two more stages. Reverse
mode reads saved forward values, so their errors enter the gradient, and an optimizer turns the
gradient into new parameters. With a contract for each operation, the bound follows one complete
training step: forward values, gradients and the next parameter state.

# Native and Reference Execution of an MLP

The `float32_semantics` example compares the two executable binary32 semantics on one network:

```terminal
# Compare the executable binary32 model with the Float32
# path on the same MLP.
scripts/lake.sh exe torchlean float32_semantics
```

It evaluates

$$`y=W_2\operatorname{ReLU}(W_1x+b_1)+b_2`

twice, first with Lean's native `Float32` and then with FloatLib's bit-level binary32
(`ExecFloat.Binary 8 23`). Both runs evaluate the same typed graph and compute the parameter and
input VJPs through `autograd.Model.vjp`, with the inputs and parameters fixed and only the scalar
type changed.

Each report lists six tensors: the output, both weight gradients, both bias gradients and the input
gradient. The final line gives their maximum absolute difference after converting the entries to
`Float`. The command reports the difference without requiring it to be zero, and a zero difference
neither distinguishes signed zeros nor inspects intermediate rounding steps. The test
`TorchLeanTest.Floats.Float32Semantics.run` is stricter: it fails unless all 16 entries are finite
and have the same bits in both runs. That is a statement about this network at these parameters,
not about `Float32` in general.

Comparing gradients exercises more of the computation than comparing outputs. A scalar output
seeded with one gives the derivative with respect to every parameter, so the printed entries must
follow the model's parameter order, and a reverse rule that sends the right numbers to the wrong
parameter tensor shows up there and not in the output. `RuntimeApprox.GraphRuns.eval_approx` and
`NF.backprop_approx_graphData`, below, turn the same comparison into theorems with explicit input
and arithmetic hypotheses.

# The Approximation Relation

Let $`x` be an ideal real tensor, $`\widehat{x}` its rounded counterpart with the same shape, and
$`\varepsilon` a bound on their coordinatewise error. A map `toSpec` interprets each rounded
scalar as a real value. TorchLean writes the relation as

$$`\operatorname{ApproxTensor}(x,\widehat x,\varepsilon)
  \quad\Longleftrightarrow\quad
  \forall i,\;
  |\operatorname{toSpec}(\widehat x_i)-x_i|\leq\varepsilon`,

where $`i` ranges over the tensor's coordinates. For `NF`, the map is `NF.toReal`, which returns
the stored real value; other runtime types use other maps. The Lean signature:

```lean (name := approxTensorSig)
#check @ApproxTensor
```
```leanOutput approxTensorSig (whitespace := lax)
@ApproxTensor : {α : Type} → [inst : Storage α] →
  {s : Shape} → (α → ℝ) → Tensor ℝ s → Tensor α s → ℝ →
  optParam (Tensor ℝ s → ℝ) maxAbs → Prop
```

The real number after the two tensors is the error bound, and the optional last argument is the
norm of their difference, by default `Tensor.maxAbs` (the largest absolute entry), which gives the
coordinatewise relation above. Because the bound is a separate argument, graph propagation can
update it without rebuilding the tensor, and the same runtime value can be related to several
ideal values, each with its own error.

A bound of $`\varepsilon` permits that much error at each coordinate, so a sum over many
coordinates can need a larger output bound even when every input satisfies the same relation.
That's why a layer theorem needs an error transformer as well as an input approximation hypothesis.

# Error Bounds for a Linear Layer

For one output coordinate, an exact affine layer computes

$$`y_j=\sum_{k=0}^{n-1}W_{jk}x_k+b_j`,

where $`j` selects an output coordinate and $`n` is the input width. Let the runtime values
$`\widehat W`, $`\widehat x` and $`\widehat b` approximate their ideal operands with coordinatewise
errors $`\varepsilon_W`, $`\varepsilon_x` and $`\varepsilon_b`. In the following calculation the
hatted operands denote their decoded real values. Expanding the perturbed product and grouping the
error in each operand gives, with the coordinate indices suppressed,

$$`
\widehat W\widehat x-Wx
=W(\widehat x-x)+x(\widehat W-W)
  +(\widehat W-W)(\widehat x-x).
`

The first term propagates input error through the exact weight, the second propagates weight error
through the exact input, and the third accounts for perturbing both. Before any arithmetic
rounding, one product therefore satisfies

$$`
|\widehat W_{jk}\widehat x_k-W_{jk}x_k|
\leq
|W_{jk}|\,\varepsilon_x
+|x_k|\,\varepsilon_W
+\varepsilon_W\varepsilon_x.
`

Arithmetic adds further error. Write $`P_k` for the total error charged to product $`k`, $`E_k`
for the accumulated error after $`k` products, and $`s_k` and $`p_k` for the ideal partial sum and
product. The rounding term $`\rho_{\rm mul}(W_{jk},x_k)` must bound multiplication rounding
throughout the operand neighborhoods given by $`\varepsilon_W` and $`\varepsilon_x`, and
$`\rho_{\rm add}(s_k,p_k)` must likewise cover the errors $`E_k` and $`P_k` of the partial sum and
product; these radii are implicit arguments of the notation. Evaluating the rounding error only at
the ideal operands wouldn't suffice. From an exact zero accumulator, a dot product accumulated left
to right satisfies the recurrence

$$`
\begin{aligned}
E_0 &= 0,\\
P_k &=
  |W_{jk}|\,\varepsilon_x
  +|x_k|\,\varepsilon_W
  +\varepsilon_W\varepsilon_x
  +\rho_{\rm mul}(W_{jk},x_k),\\
E_{k+1} &= E_k+P_k+\rho_{\rm add}(s_k,p_k).
\end{aligned}
`

Each step adds the previous sum's error, the new product's error and the rounding of their sum.
After the last product come $`\varepsilon_b` and the rounding of the bias addition. The local
rounding bounds must cover the operands this execution actually reaches, which is why the theorem
needs both a reduction order and magnitude information.

TorchLean's `NF` backend implements this style of propagation, with bounds computed from runtime
operands. In `NF.productError`, the magnitude terms use the decoded rounded operands where the
recurrence has the ideal $`W_{jk}` and $`x_k`, and the local rounding terms are half-ULP bounds at
the runtime product and sum before rounding. The implementation follows the same decomposition
from the same zero accumulator, but its bound expression isn't identical to the display. Matrix
multiplication, convolution, reductions and scalar arithmetic each provide an error transformer
and a theorem proving it valid.

The two sources of error in a dot product respond to different fixes. The represented weights and
inputs may already differ from the intended real data, and every multiplication and addition rounds
again. Exact arithmetic on the represented operands would remove only the second, and exactly
represented data don't make the intermediate products or sums representable. Keeping the two
contributions separate shows which part of a failed bound to improve: a more accurate parameter
conversion and a different accumulation algorithm solve different problems.

# Worst-Case Bounds and Observed Error

The dot-product recurrence bounds absolute error without exploiting cancellation between local
rounding errors, and it isn't automatically linear in the number of terms, since the local
magnitudes and rounding bounds may grow too. Under the classical relative-error model, with
$`nu<1` and no problematic underflow or overflow, a sequential sum satisfies

$$`|\widehat S-S|\leq\gamma_n\sum_i|x_i|,\qquad
\gamma_n=(n u)/(1-n u).`

Here $`u=2^{-24}` for binary32, and using $`n` instead of $`n-1` is a conservative convention. For
nonnegative terms with nonzero sum this becomes a relative bound of $`\gamma_n`. With mixed signs,
dividing by $`|S|` leaves the condition factor $`\sum_i|x_i|/|S|`.

The experiment below sums the harmonic series in binary32 and compares it with a binary64
reference. Its terms are positive, so the condition factor is one. Each term is computed in
binary64 and converted to binary32, so the observed difference includes the term conversion as
well as the accumulation. The printed $`\gamma_n` is a comparison scale, not a Lean proof about this
experiment.

```lean (name := gammaGrow)
-- The binary64 sum is a numerical reference, not an
-- exact-real oracle.
def harm32 (n : Nat) : (ExecFloat.Binary 8 23) :=
  (List.range n).foldl
    (fun acc k =>
      ExecFloat.add acc
        ((ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
          (1.0 / Nat.toFloat (k + 1))))
    0

def harm64 (n : Nat) : Float :=
  (List.range n).foldl
    (fun acc k => acc + 1.0 / Nat.toFloat (k + 1)) 0.0

-- Unit roundoff for binary32, and Higham's growth factor.
def u32 : Float := 1.0 / 16777216.0

def gammaN (n : Nat) : Float :=
  Nat.toFloat n * u32 / (1.0 - Nat.toFloat n * u32)

#eval do
  for n in [4, 16, 64, 256, 1024, 4096] do
    let ideal := harm64 n
    let got :=
      (ExecFloat.Binary.toFloat32 (harm32 n)).toFloat
    let rel := ((got - ideal) / ideal).abs
    IO.println s!"n={n} observed={rel / u32} u  \
      bound={gammaN n / u32} u"
```
```leanOutput gammaGrow (whitespace := lax)
n=4 observed=1.280000 u  bound=4.000001 u
n=16 observed=0.164718 u  bound=16.000015 u
n=64 observed=2.872767 u  bound=64.000244 u
n=256 observed=2.237023 u  bound=256.003906 u
n=1024 observed=16.215394 u  bound=1024.062504 u
n=4096 observed=8.159338 u  bound=4097.000244 u
```

Both columns are in multiples of $`u`. The worst-case factor grows like $`n`, while the observed
error is much smaller at the larger lengths and isn't monotone. These deterministic data don't
establish a random-walk law or a $`\sqrt n` growth rate.

A worst-case bound need not predict typical error, and it can be sharpened with more facts about
the inputs or intermediate values. Changing the program is another route: compensated summation, a
pairwise reduction with logarithmic depth, or a wider accumulator. Each needs an error contract for
the arithmetic it actually performs. `SumResult.enclosure`, below, states its hypotheses
explicitly, and it doesn't certify the printed $`\gamma_n` column unconditionally.

# Sequential, Pairwise and Compensated Summation

Keep the converted harmonic terms fixed and change only the accumulation algorithm. The naive
column is the `harm32` fold from above, and the pairwise column adds neighbors in rounds until
one value remains. Kahan summation keeps a correction for the rounding lost at the previous
addition and subtracts it from the next term. All three are compared with the same binary64
reference.

```lean (name := sumStrategies)
-- The term of the naive `harm32` fold.
def harmTerm (k : Nat) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (1.0 / Nat.toFloat (k + 1))

-- An odd element is carried to the next round unchanged.
def harmPairwise32 (n : Nat) :
    (ExecFloat.Binary 8 23) := Id.run do
  let mut level : Array (ExecFloat.Binary 8 23) :=
    (Array.range n).map harmTerm
  while level.size > 1 do
    let mut next : Array (ExecFloat.Binary 8 23) := #[]
    for i in [0 : level.size / 2] do
      next := next.push
        (ExecFloat.add level[2 * i]! level[2 * i + 1]!)
    if level.size % 2 == 1 then
      next := next.push level[level.size - 1]!
    level := next
  pure level[0]!

-- Kahan's correction estimates the addition error as
-- (next - total) - adjusted and subtracts it from the
-- next term.
def harmKahan32 (n : Nat) : (ExecFloat.Binary 8 23) :=
  ((List.range n).foldl
    (fun (state : (ExecFloat.Binary 8 23) ×
        (ExecFloat.Binary 8 23)) k =>
      let (total, drift) := state
      let adjusted := ExecFloat.sub (harmTerm k) drift
      let next := ExecFloat.add total adjusted
      let recovered := ExecFloat.sub next total
      (next, ExecFloat.sub recovered adjusted))
    (0, 0)).fst

#eval do
  for n in [64, 256, 1024, 4096] do
    let ideal := harm64 n
    let err := fun (got : (ExecFloat.Binary 8 23)) =>
      (((ExecFloat.Binary.toFloat32 got).toFloat - ideal)
        / ideal).abs / u32
    IO.println s!"n={n} naive={err (harm32 n)} \
      pairwise={err (harmPairwise32 n)} \
      kahan={err (harmKahan32 n)}"
```
```leanOutput sumStrategies (whitespace := lax)
n=64 naive=2.872767 pairwise=1.186388 kahan=0.499992
n=256 naive=2.237023 pairwise=0.930761 kahan=0.375501
n=1024 naive=16.215394 pairwise=1.300308 kahan=0.234945
n=4096 naive=8.159338 pairwise=2.763110 kahan=0.964368
```

Pairwise summation stays below three units of roundoff across a factor of sixty-four in length,
while the naive fold reaches sixteen. A depth-based worst-case analysis explains part of this: in a
4096-term pairwise reduction every input passes through twelve additions instead of up to 4096,
and the classical bound replaces $`\gamma_n` by $`\gamma_{\lceil\log_2 n\rceil}`, about twelve
units of roundoff at $`n=4096` instead of four thousand. Kahan summation stays below one unit in
these four runs. In the code, `recovered` subtracts the old total from the new one to estimate how
much of `adjusted` entered the accumulator, and the difference is kept as `drift` and subtracted
from the next term. That explains the role of the correction; it doesn't turn these measurements
into a general error bound.

TorchLean's reduction theory represents schedules such as the pairwise one as FloatLib
`ReductionTree`s. `SumResult leaf xs r` says that some schedule over some permutation of the inputs
`xs`, with `leaf` computing each input's value (`id` for a sum), produces `r` with finite leaf
values and finite intermediate results. The enclosure theorem bounds the error of whichever
schedule that was:

```lean (name := sumTreeEnc)
-- Binary32 uses the tree's own representable operands.
#check @SumResult.enclosure
```

At binary32 the corollary uses $`u=2^{-24}` (the format's `Model.unitRoundoffAt`) and requires
finite inputs and finite intermediate sums. It reuses FloatLib's addition bound on the tree's own
representable operands, subnormal sums included, and doesn't assume a relative rounding bound for
arbitrary real operands, which the unit roundoff can't supply near zero.

The factor `(1 + u) ^ t.nodeCount` is $`(1+u)^{n-1}` for $`n` leaves, since a tree with $`n` leaves
performs $`n-1` additions. It doesn't depend on the depth, so it charges a balanced schedule the
same factor as a sequential one. `evalSum_enclosure_depth` bounds one tree in its depth instead,
which is logarithmic for a balanced schedule. The library doesn't provide a complete error contract
for compensated summation. Its Sterbenz subtraction lemma is one ingredient, but it doesn't by
itself prove anything about `harmKahan32`.

The witness tree records an allowed order. Its permutation condition keeps every supplied summand
with its multiplicity, so it doesn't permit dropping a term. With the leaf map `mulLeaf`, the
executable product of an operand pair, the same theorem bounds the accumulation of a dot product's
already-rounded products. Comparing with the original real dot product also needs the
multiplication errors, which `SumResult.enclosure_of_leaf` takes as hypotheses on the leaves.
Neither theorem identifies the schedule used by an external GPU kernel.

# Cancellation and Relative Error

The harmonic terms were positive, so their sum and their sum of absolute values were equal. With
mixed signs, cancellation can make the final sum much smaller than the intermediate magnitudes.
Add a large number, a small one and the negative of the large one from left to right:

```lean (name := cancelSum)
def cancelTerms : Array (ExecFloat.Binary 8 23) :=
  #[ (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32) 1.0e8
   , (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32) 1.0
   , (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
       (-1.0e8) ]

def foldLeft32 (xs : Array (ExecFloat.Binary 8 23)) :
    (ExecFloat.Binary 8 23) :=
  xs.foldl ExecFloat.add 0

-- The same three numbers, small term last.
def cancelReordered : Array (ExecFloat.Binary 8 23) :=
  #[ cancelTerms[0]!, cancelTerms[2]!, cancelTerms[1]! ]

#eval do
  let sumAbs :=
    cancelTerms.foldl
      (fun acc (x : (ExecFloat.Binary 8 23)) =>
        acc + (ExecFloat.Binary.toFloat32 x).toFloat.abs)
      0.0
  -- Growth factor for a three-leaf schedule: (1+u)^2 - 1.
  let growth := (1.0 + u32) * (1.0 + u32) - 1.0
  let naive :=
    (ExecFloat.Binary.toFloat32
      (foldLeft32 cancelTerms)).toFloat
  let reordered :=
    (ExecFloat.Binary.toFloat32
      (foldLeft32 cancelReordered)).toFloat
  IO.println s!"naive     = {naive}"
  IO.println s!"reordered = {reordered}"
  IO.println s!"exact     = 1.0"
  IO.println s!"sumAbs    = {sumAbs}"
  IO.println s!"bound     = {growth * sumAbs}"
```
```leanOutput cancelSum (whitespace := lax)
naive     = 0.000000
reordered = 1.000000
exact     = 1.0
sumAbs    = 200000001.000000
bound     = 23.841859
```

The left-to-right order loses the answer completely. Near $`10^8` the binary32 spacing is $`8`, so
`1e8 + 1` returns `1e8` and the final subtraction returns zero, a relative error of one hundred
percent. With the small term moved to the end, the same three numbers add up exactly.

The bound of `SumResult.enclosure` scales with `sumAbs`, the sum of absolute values. Here that is
about $`2\times 10^8` while the answer is $`1`, so the growth formula gives an absolute bound of
about twenty-four against an observed error of one. Turning an absolute bound into relative
accuracy requires the condition number $`\sum_i|x_i|\,/\,|\sum_i x_i|`, about $`2\times 10^8` on
this input. An absolute-error certificate can therefore be sound and still give a weak relative
bound on a nearly cancelled result, and reporting `sumAbs` beside the bound makes that scale
visible.

The order matters as well: the same inputs gave either zero or one. `SumResult` allows any
permutation of the inputs, while applying a theorem about one particular schedule requires
establishing that the runtime used that schedule. Compensated summation tries to keep the unit
lost at the first addition, and a guarantee for that program would need an argument about its
correction variable as well as a bound on each primitive operation.

# Lipschitz Bounds for ReLU

ReLU is 1-Lipschitz:

$$`
|\operatorname{ReLU}(u)-\operatorname{ReLU}(v)|
\leq |u-v|.
`

In Lean, with ReLU written as `max 0`, this is Mathlib's `abs_max_sub_max_le_abs`, which proves
`|max a c - max b c| ≤ |a - b|` for every `c`, at `c = 0`:

```lean
example (u v : ℝ) :
    |max 0 u - max 0 v| ≤ |u - v| := by
  simpa only [max_comm (0 : ℝ)] using
    abs_max_sub_max_le_abs u v 0
```

If the runtime ReLU is exact for the declared scalar semantics, an incoming bound $`\varepsilon`
stays $`\varepsilon`. The bound holds for every pair of inputs, including $`u` and $`v` on opposite
sides of zero, where the derivative jumps. For tensors, TorchLean states the same fact in the
$`\ell_2` metric, for every shape:

```lean (name := reluTensorSig)
#check @dist_relu_le
```
```leanOutput reluTensorSig (whitespace := lax)
@dist_relu_le : ∀ {s : Shape} (x y : Tensor ℝ s), dist x.relu y.relu ≤ dist x y
```

Forward and backward sensitivity differ here. A small perturbation can leave the ReLU output close
while changing which VJP branch is selected, so the backward approximation carries branch
hypotheses, or a bound that covers both branches, instead of reusing the forward proof.

# Range Conditions for Softmax and Normalization

For a nonlinear operation such as softmax, a global absolute-error rule is usually too weak.
TorchLean's stable softmax subtracts the row maximum first:

$$`
\operatorname{softmax}(z)_i
=
\frac{\exp(z_i-\max_j z_j)}
     {\sum_k\exp(z_k-\max_j z_j)}.
`

For a nonempty row of real logits, every shifted exponent input is nonpositive, the denominator is
at least one, and the output lies in $`[0,1]`; floating-point NaNs and infinities need separate
treatment. These range facts control the local Lipschitz and rounding terms.

For layer normalization, let $`\mu` be the mean over the normalized coordinates and $`\sigma^2`
their variance. The positive stabilization constant $`\epsilon` is part of the operation (distinct
from the error bounds $`\varepsilon`), and the calculation proceeds through

$$`
x
\longmapsto \mu
\longmapsto x-\mu
\longmapsto (x-\mu)^2
\longmapsto \sigma^2+\epsilon
\longmapsto \sqrt{\sigma^2+\epsilon}
\longmapsto
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}.
`

Adding $`\epsilon` gives the exact stabilized variance a positive lower bound, and rounding errors
must be small enough to preserve that margin. `ApproxTensor.normalize`, which bounds batch
normalization with running statistics $`\mu` and $`\sigma^2`, assumes a lower bound $`\eta>0` for
the exact stabilized variance, with premises `stabilizedError < η` and `stdError < Real.sqrt η`.
The first keeps the perturbed square-root input positive, and the second keeps the perturbed
denominator away from zero. Its error trace composes the subtraction, stabilization, square-root,
division and affine-scaling bounds from the supplied error bounds for the input, mean, variance
and affine parameters.

The two margins protect different stages, the square root and the division, and have different
units. Positivity of $`\epsilon` alone establishes neither. Both are mathematical premises about a
noncomputable trace, not comparisons performed by an executable checker.

# Composition over a Graph

A proof-bearing approximation graph stores, for every node:

- the executable node of its operation at `ℝ`, with the exact forward, JVP and VJP
- the executable node at the rounded scalar, with the rounded forward, JVP and VJP
- an error transformer for the forward result, with the premise under which it holds
- for a reverse graph, an error transformer for the VJP
- for a tangent graph, an error transformer for the JVP
- proofs for the transformers

`RuntimeApprox.eval_approx` follows the graph in topological order. If the input context
satisfies its declared bounds and the premises of the nodes hold (`RuntimeApprox.evalPremises`),
the runtime output context satisfies the bounds computed by `RuntimeApprox.evalBounds`.

The executable graph interpreter uses `GraphData`. A program recorded once at `ℝ` and once at the
rounded scalar gives two of them, `gR` and `gA`. `RuntimeApprox.GraphRuns` says that the
executable nodes of the approximation graph `G` are, node by node, those of `gR` and `gA`, so that
`gR` and `gA` are the executable graphs of `G` (`GraphRuns.eq`). One theorem reads the forward
result on them:

```lean (name := evalApproxSig)
#check @RuntimeApprox.GraphRuns.eval_approx
```
```leanOutput evalApproxSig (whitespace := lax)
@RuntimeApprox.GraphRuns.eval_approx :
  ∀ {α : Type} [inst : Storage α] {toSpec : α → ℝ} {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA}
    {Γ : List Shape} {ss : SnocList Shape} {gR : Tape.GraphData ℝ ΔR Γ ss}
    {gA : Tape.GraphData α ΔA Γ ss}
    {G : SnocGraph (RuntimeApprox.FwdNode toSpec dR dA) Γ ss},
  RuntimeApprox.GraphRuns (fun {Δ} {τ} => RuntimeApprox.FwdNode.Runs dR dA) gR gA G →
    ∀ (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : RuntimeApprox.ErrorBounds Γ),
      RuntimeApprox.ApproxCtx toSpec xS xR epsIn →
        RuntimeApprox.evalPremises G epsIn xR →
          RuntimeApprox.ApproxCtx toSpec (gR.eval xS dR) (gA.eval xR dA)
            (RuntimeApprox.evalBounds G epsIn xR)
```

`Γ` lists the input shapes and `ss` the shapes appended by the graph, and `dR` and `dA` are the
environments the two executable graphs read. The hypothesis `ApproxCtx` relates the exact input
pack `xS` to the rounded pack `xR` with bounds `epsIn`. The conclusion relates the exact
evaluation of `gR` at `xS` to the rounded evaluation of `gA` at `xR`, with one bound per context
entry from `RuntimeApprox.evalBounds`. The proof composes the local contracts stored in the nodes
of `G`, so it holds for every graph and every scalar `α`. The caller builds `G` and proves that it
runs as `gR` and `gA`. `GraphRuns.backpropCtx_approx` and `GraphRuns.jvpCtx_approx` do the same for
the reverse and tangent passes, over reverse and tangent graphs.

The conclusion covers the whole accumulated context, not only the final output: inputs and
intermediate node values keep their bounds. The reverse pass needs exactly this, since a local VJP
may read saved forward values. The shape lists in the signature keep those saved entries aligned
with their error bounds, and a comparison of outputs alone would leave the reverse induction
without them.

# Error in the Reverse Pass

Reverse mode starts from a seed cotangent and applies local VJPs from the outputs back to the
inputs and parameters. For a composition $`h(x)=g(f(x))`, let $`\bar h` be the seed cotangent at
the output and $`J_f`, $`J_g` the Jacobians of the two functions. The input cotangent is

$$`
\bar x
=J_f(x)^\mathsf{T}
  J_g(f(x))^\mathsf{T}\bar h.
`

Reading right to left, the VJP of $`g` maps the seed to a cotangent at the intermediate value
$`f(x)`, and the VJP of $`f` maps that back to the input. The rounded pass perturbs the saved
forward values, the seed, each local VJP and every gradient accumulation.
`RuntimeApprox.backpropBounds` mirrors the runtime traversal and computes the resulting error
context, and the backward theorem adds a second `ApproxCtx` hypothesis for the seed:

```lean (name := backpropApproxSig)
#check @NF.backprop_approx_graphData
```
```leanOutput backpropApproxSig (whitespace := lax)
@NF.backprop_approx_graphData :
  ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ}
    [ValidRndToNearest rnd] {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA} {Γ : List Shape}
    {ss : SnocList Shape}
    {gR : Tape.GraphData ℝ ΔR Γ ss} {gA : Tape.GraphData (NF β fexp rnd) ΔA Γ ss}
    {g : SnocGraph (RuntimeApprox.RevNode NF.toReal dR dA) Γ ss},
  RuntimeApprox.GraphRuns (fun {Δ} {τ} => RuntimeApprox.RevNode.Runs dR dA) gR gA g →
    ∀ (xS : TensorPack ℝ Γ) (xR : TensorPack (NF β fexp rnd) Γ)
      (epsIn : RuntimeApprox.ErrorBounds Γ) (seedS : TensorPack ℝ (Γ ++ ↑ss))
      (seedR : TensorPack (NF β fexp rnd) (Γ ++ ↑ss))
      (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ↑ss)),
      RuntimeApprox.ApproxCtx NF.toReal xS xR epsIn →
        RuntimeApprox.ApproxCtx NF.toReal seedS seedR epsSeed →
          RuntimeApprox.evalPremises
              (SnocGraph.map (fun {Δ} {τ} => RuntimeApprox.RevNode.toFwdNode) g) epsIn xR →
            RuntimeApprox.backpropPremises epsIn xR (fun {Δ} => NF.ctxAddBound) g epsSeed
                seedR →
              RuntimeApprox.ApproxCtx NF.toReal (gR.backpropCtx xS dR seedS)
                (gA.backpropCtx xR dA seedR)
                (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR fun {Δ} =>
                  NF.ctxAddBound)
```

`GraphData.backpropCtx` therefore stays within the computed bounds whenever the inputs and the seed
satisfy their initial approximation relations and the premises of the forward and reverse node
bounds hold. The forward premises are those of `g.map RevNode.toFwdNode`, the same nodes without
their VJP data. The two instance arguments are the nearest-rounding hypotheses: the exponent
policy is valid and the integer rounder rounds to nearest.

The seed is numerical input to the reverse computation. Scaling it scales the ideal VJP, and its
errors propagate through the local reverse rules. Fan-out adds a second issue: two paths can
contribute to the same earlier variable, their contributions must be summed, and that sum rounds
too. The accumulation bound `NF.ctxAddBound` in the theorem accounts for this shared-variable
case, which bounds on each local VJP in isolation don't cover.

# Optimizer Updates

For parameters $`\theta`, gradient $`g` and learning rate $`\eta`, SGD computes

$$`\theta^+=\theta-\eta g`.

If $`\widehat\theta`, $`\widehat\eta` and $`\widehat g` approximate their ideal values, the next
parameter bound combines the old parameter error, the learning-rate error, the gradient error and
the rounding of the multiplication and subtraction. Momentum adds a state recurrence. AdamW, as
introduced by {Informal.citet adamw2019}[], adds first and second moments, bias correction, a
square root, a division and decoupled weight decay.

Instead of building each optimizer into the graph theorem, TorchLean states an interface,
`optim.Contract`. A contract supplies:

- exact and rounded optimizer states
- an approximation relation for the state
- per-step assumptions, such as the denominator margins of an adaptive optimizer
- exact and rounded update functions
- an error transformer for the new state and parameters
- a theorem that the transformer is sound

The generic theorem takes one parameter gradient from reverse mode and passes it through an
optimizer satisfying that interface. Its statement carries the graph, the optimizer contract, the
exact and runtime states and their error bounds to a conclusion about the updated state:

```lean
-- An optimizer consumes the gradient bound derived from
-- this graph.
example :=
  @NF.update_approx_graphData
```

SGD, momentum SGD and AdamW use this same graph theorem through their contracts
`NF.SGD.contract`, `NF.MomentumSGD.contract` and `NF.AdamW.contract`, and AdamW's also carries the
positivity margin needed for its square-root denominator.

For an SGD step with an exact learning rate, a gradient error of $`\varepsilon_g` contributes at
most $`|\eta|\varepsilon_g` before the update's own rounding. The optimizer layer translates
gradient accuracy into parameter accuracy. It doesn't say that the loss decreases: a descent
argument needs properties of the loss and a suitable step size, and a multi-step numerical argument
must also relate the states and gradients supplied at every later step.

The executable training layer covers more optimizers than these three contracts. `optim.Config`
covers SGD, momentum SGD, AdaGrad, RMSProp, Adam, AdamW, Adadelta, Muon and SOAP,
`optim.Optimizer.galoreSGD` adds GaLore-style projected SGD, and `Trainer.Schedule` adds
learning-rate schedules. The other optimizers are implemented and tested, but they don't inherit
the numerical refinement theorems.

# Graph Numerical Certificates

On the executable side, the companion to these theorems works over graphs of registered operators
(`TorchLean.IR.Graph`). The example builds a two-layer MLP from ordinary IR operations:

```
-- Each operation needs a numerical rule.
input [1,2]
  -> matmul [2,3]
  -> add bias [1,3]
  -> ReLU
  -> matmul [3,1]
  -> add bias [1,1]
```

The command generates outward-rounded binary32 ranges for every node, binds them to the selected
backend profile, and replays a concrete FloatLib binary32 execution. The same file certifies and
replays a scalar graph, and `tamperedCheck` replaces an addition range with `[0,0]`, which
certificate validation rejects. Backend-policy checks are part of the certificate machinery, but
these examples don't exercise every policy or failure mode.

Open {src "TorchLeanExamples/DeepDives/Floats/GraphNumericalCertificate.lean"}[
`GraphNumericalCertificate.lean`] and find `MLP.graph`, `MLP.sources`, `MLP.payload`,
`MLP.certificate` and `MLP.replay`. Change one weight source interval so that it excludes the
payload value, and `MLP.replay` reports the node whose value escaped its claimed enclosure.

These are artifact checks and a concrete replay. Rejecting the changed interval shows that
validation uses the reconstructed ranges when it decides acceptance. An error-width argument has
another premise: the exact real execution must lie in the same ranges. Once both values are
enclosed, their distance is at most the interval width, so a narrow interval bounds the error too.
A successful replay supplies only the rounded side of that argument.

# Training Error Traces

`traceTrainingStep` assembles the propagated bounds into a report. Its data layout, with empty
arrays in place of the bounds a calculation would supply:

```lean
-- An empty report: the layout only, no numerical evidence.
def emptyTrace : NF.TrainingStepTrace where
  optimizerName := "sgd"
  parameterIndex := 0
  forwardErrors := #[]
  backwardErrors := #[]
  gradientError := 0
  parameterError := 0
  optimizerStateErrors := #[]
  assumptions := #[]
```

The numeric fields store error bounds. `forwardErrors` and `backwardErrors` follow typed-context
order, including the input context and the appended node results. `gradientError` and
`parameterError` summarize the parameter selected by `parameterIndex`, and `assumptions` records
the numbers the caller supplied, so a displayed bound can be read together with the conditions it
was computed from.

Nothing in the trace depends on the architecture. It identifies the parameter only by
`parameterIndex`, its position in the input context, and propagation needs only the typed graph and
that index. The trace is a proof-level report: its bounds are Lean reals, and an executable
display needs a computable representation and a justified conversion. A `TrainingStepTrace` record
carries no proofs of its fields.

Applying the combined theorem requires a graph of covered operators, initial approximation bounds,
an optimizer with a numerical contract, and arithmetic assumptions matching the execution. For the
MLP, these include the order of each dot product and the branch conditions of the ReLU VJP. The
connection of a native provider to that arithmetic remains part of the backend contract.

# Prior Work

The basic facts about rounding used throughout this page, error measured in ULPs and relative
error, cancellation and the failure of associativity, are surveyed in
{Informal.citet goldberg1991}[]. The forward error analysis, the $`\gamma_n` notation and the
summation bounds follow Higham's monograph (2002), and the handbook of Muller et al. is the
standard reference for ULPs, exactness, fused multiply-add and reduction behavior. Higham's
earlier study of floating-point summation (1993) compares the accuracy of different summation
orders, including pairwise and compensated summation, which is the comparison the summation
experiment above repeats at small scale. Blanchard, Higham and Mary (2020) propose and analyze a
class of blocked summation algorithms, and Hallman and Ipsen (2021) give deterministic and
probabilistic bounds for summation, which bear on the gap between the worst-case column and the
observed error in the harmonic-sum experiment. Demmel and Nguyen (2013) and Ahrens, Demmel and
Nguyen (2020) take the other approach to order dependence: summation algorithms whose result
doesn't depend on the order at all.

On the formal side, FloatLib's generic theory follows the vocabulary of Flocq
{Informal.citep flocq2011}[], which keeps format and rounding as separate parameters, and
{Informal.citet boldo2015}[] use Flocq to verify the compilation of floating-point computations in
CompCert. Neural-network verification has its own reason to care:
{Informal.citet jiarinard2020}[] show that verifiers which model floating-point arithmetic
inaccurately can be exploited systematically, producing inputs that contradict the robustness
claims of a complete verifier. For the reverse pass, {Informal.citet baydin2018}[] survey the
mechanism of automatic differentiation that the backward theorem follows.

TorchLean's contribution here is the composition. The local bounds are carried through TorchLean's
typed graphs as Lean theorems, for the forward pass, the reverse pass with saved values and fan-out
accumulation, and one optimizer step, with every hypothesis on the arithmetic and the reduction
order stated in the theorem.

# References

- Nicholas J. Higham,
  [*Accuracy and Stability of Numerical Algorithms*](https://doi.org/10.1137/1.9780898718027),
  second edition, SIAM, 2002, for forward error, backward error, and the standard $`\gamma_n` style
  of accumulated rounding analysis.
- Nicholas J. Higham,
  [The Accuracy of Floating Point Summation](https://doi.org/10.1137/0914050), SIAM Journal on
  Scientific Computing 14(4), 1993.
- Jean-Michel Muller et al.,
  [*Handbook of Floating-Point Arithmetic*](https://doi.org/10.1007/978-3-319-76526-6),
  second edition, for ULPs, exactness, FMA, and reduction behavior.
- Blanchard, Higham and Mary,
  [A Class of Fast and Accurate Summation Algorithms](https://doi.org/10.1137/19M1257780), SIAM
  Journal on Scientific Computing 42(3), 2020.
- Hallman and Ipsen,
  [Deterministic and Probabilistic Error Bounds for Floating Point Summation
  Algorithms](https://arxiv.org/abs/2107.01604), 2021.
- Demmel and Nguyen,
  [Fast Reproducible Floating-Point Summation](https://doi.org/10.1109/ARITH.2013.9), ARITH 2013.
- Ahrens, Demmel and Nguyen,
  [Algorithms for Efficient Reproducible Floating Point
  Summation](https://doi.org/10.1145/3389360), ACM Transactions on Mathematical Software 46(3),
  2020.

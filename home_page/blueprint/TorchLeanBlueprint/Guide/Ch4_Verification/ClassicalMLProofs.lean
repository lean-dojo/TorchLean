import VersoManual
import TorchLean.NN.Models.Hopfield.Convergence
import TorchLean.NN.Models.Hopfield.Dynamics
import TorchLean.NN.UniversalApproximation.Product
import TorchLean.NN.UniversalApproximation.TensorInput
import TorchLean.NN.StateSpace.Causality
import TorchLean.NN.Models.Hopfield
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The three developments in this chapter live in five namespaces: the executable Hopfield spec, its
-- proofs, the ReLU bridge and its multiplication construction, and the state-space causality
-- proofs. Opening them here lets each `#check` and each small definition fit inside Verso's narrow
-- code column.
open TorchLean.Hopfield
open TorchLean.UniversalApproximation
open TorchLean.Mamba.DiagonalBlock TorchLean.S4
open TorchLean (Tensor Storage)
open TorchLean (Context)

-- Most signatures here print wider than this file's 100-column limit, so their `leanOutput` blocks
-- ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows each
-- message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: structural proofs about models, such as Hopfield energy and ReLU identities. -/

#doc (Manual) "Structural Model Proofs" =>
%%%
tag := "classical-ml-proofs"
%%%

The theorems on this page follow from the equations of a model alone, independently of training
and of any particular kernel. They concern three classes of models.

- Hopfield networks. For real weights that are symmetric with zero diagonal, an asynchronous
  update never increases the energy, and from every initial state repeated cyclic sweeps reach a
  fixed point within $`2^n` sweeps.
- ReLU networks. Exact identities such as $`\operatorname{ReLU}(u)-\operatorname{ReLU}(-u)=u` and a
  uniform approximation of multiplication on a bounded box are building blocks for larger
  approximation constructions.
- State-space models. The S4 and Mamba recurrences are causal: appending later inputs leaves every
  earlier output unchanged.

All of them are statements about the mathematical specifications. Carrying a result to a CUDA or
other native implementation also requires a theorem relating that implementation to the
specification.

# Hopfield Networks

A TorchLean Hopfield state is a Boolean vector, and its parameters are a weight matrix together
with a threshold vector. We follow the energy argument of {Informal.citet hopfield1982}[] for
asynchronous updates. The state and parameter types:

```lean (name := hopfieldTypes)
-- Inspect the dimension-indexed state and parameter types
-- used by both rational and real models.
#check @State
#check @Params
```

```leanOutput hopfieldTypes
State : ℕ → Type
```

`State n` unfolds to `Fin n → Bool`, a function returning one bit for each valid neuron index. The
activation map reads `true` as $`+1` and `false` as $`-1`, so the Boolean type is a storage
choice: in the energies below, a `false` neuron contributes $`-1` to the sums, not $`0`.
`List.ofFn` in the examples only displays the bits in index order. `Params α n` has the fields
`W : Fin n → Fin n → α` and `θ : Fin n → α` and is polymorphic in the scalar, so the same structure
serves the exact `Rat` runs below and the real-valued theorems.

For a state `s` with activations $`x_i\in\{-1,+1\}`, neuron `u` receives the net input

$$`\operatorname{net}_u(s)=\sum_j W_{uj}x_j.`

`updateAt p s u` changes only coordinate `u`, using

$$`x_u'=
\begin{cases}
+1,&\theta_u\leq\operatorname{net}_u(s),\\
-1,&\operatorname{net}_u(s)<\theta_u.
\end{cases}`

The comparison is non-strict, so ties go to $`+1`. Descriptions on paper often leave this case
open, and it matters in the convergence proof below.

The energy is

$$`E(s)
=-\frac12\sum_i\sum_j W_{ij}x_i x_j
 +\sum_i\theta_i x_i.`

The definition adds each sum to zero in increasing index and computes the half as `1 / (1 + 1)`,
so it needs only the scalar operations, not the laws of a field. The algebraic laws, the order and
the assumptions on the weights appear in the theorems instead:

```lean (name := energySig)
-- The energy expression needs the operations it uses, not
-- the laws of a field.
#check @energy
```

```leanOutput energySig (whitespace := lax)
@energy : {α : Type} →
  [Add α] → [Mul α] → [Zero α] → [One α] → [Neg α] → [Div α] → {n : ℕ} → Params α n → State n → α
```

`Rat` supplies these operations with exact arithmetic, so the experiments below evaluate the energy
without rounding. Over `ℝ`, `energy_eq_energyVec` rewrites the folds as the finite sums of the
formula above, which is the form the energy theorems use.

For symmetric weights with zero diagonal,

$$`W_{ij}=W_{ji},
\qquad W_{ii}=0,`

the theorem {src "TorchLean/NN/Models/Hopfield/Energy.lean"}[`energy_updateAt_le`] states that a
single asynchronous update does not increase the energy:

$$`E(\operatorname{updateAt}(p,s,u))\leq E(s).`

```lean (name := energyLe)
-- The order conclusion applies to real weights satisfying
-- symmetry and a zero diagonal.
#check @energy_updateAt_le
```

```leanOutput energyLe (whitespace := lax)
@energy_updateAt_le : ∀ {n : ℕ} (p : Params ℝ n),
  (Matrix.of p.W).IsSymm → (Matrix.of p.W).diag = 0 →
    ∀ (s : State n) (u : Fin n), energy p (updateAt p s u) ≤ energy p s
```

`Params` admits arbitrary weights, and the hypotheses `(Matrix.of p.W).IsSymm` and
`(Matrix.of p.W).diag = 0` restrict the theorem to the networks it covers. Asymmetric networks
remain executable, which lets us examine below where the energy argument fails.

The proof expands the quadratic energy difference. Symmetry makes the changed row and column
contribute the same net-input term, and the zero diagonal removes the self-interaction. Writing
$`x_u` and $`x'_u` for the activation of the updated neuron before and after the update, the
difference is

$$`E(s')-E(s)=(x'_u-x_u)(\theta_u-\operatorname{net}_u(s)).`

If a negative activation becomes positive, the first factor is $`2` and the threshold comparison
makes the second nonpositive. If a positive activation becomes negative, the first factor is
$`-2` and the second is positive. In both cases the product is nonpositive. A negative activation
at a tie becomes positive while the second factor is zero, so a change of state need not decrease
the energy strictly. When the coordinate changes and the net input differs from the threshold,
`energy_updateAt_lt_of_net_ne` gives a strict decrease.

## A Two-Neuron Example

Take two mutually excitatory neurons with zero thresholds and initial state `[+1,-1]`. Each neuron
receives the other neuron's activation with weight one:

```lean (name := hopfieldRun)
-- Use mutual excitation so neuron one copies the positive
-- activation of neuron zero.
def excitatory : Params Rat 2 where
  W := fun i j => if i = j then 0 else 1
  θ := fun _ => 0

def before : State 2 := fun i => i = 0
def after : State 2 := updateAt excitatory before 1
```

The states before and after updating neuron `1`:

```lean (name := hopfieldStates)
-- Display the Boolean states in neuron order. True and
-- false encode positive and negative activation.
#eval List.ofFn before
#eval List.ofFn after
```

```leanOutput hopfieldStates
[true, false]
```

```leanOutput hopfieldStates
[true, true]
```

The corresponding energies are:

```lean (name := hopfieldEnergy)
-- Compute the two rational energies exactly, before and
-- after the single-coordinate update.
#eval energy excitatory before
#eval energy excitatory after
```

```leanOutput hopfieldEnergy
1
```

```leanOutput hopfieldEnergy
-1
```

Neuron `1` receives net input `+1`, so its activation changes from `-1` to `+1`. Both off-diagonal
products in the energy change from negative to positive, and the exact energy falls from `1` to
`-1`. Changing `W 0 1` without changing `W 1 0` still gives an executable state sequence, but the
real-valued counterpart no longer satisfies the premise `(Matrix.of p.W).IsSymm` of
`energy_updateAt_le`. A nonzero diagonal weight likewise leaves the program runnable and violates
the premise `(Matrix.of p.W).diag = 0`.

## Ties And Convergence

If every change of state strictly lowered the energy, finiteness of the state space would rule out
cycles at once. With ties sent to `+1`, a state can change at equal energy, so TorchLean uses the
number of positive neurons,

$$`\operatorname{pluses}(s)
=|\{i\mid s_i=\texttt{true}\}|,`

as a secondary progress measure. For symmetric weights with zero diagonal and a full cyclic sweep
that changes the state, `cycleUpdate_progress` proves that

- either the energy strictly decreases,
- or the energy is unchanged and `pluses` strictly increases.

```lean (name := progress)
-- A changed sweep must decrease energy or increase the
-- positive count at unchanged energy.
#check @cycleUpdate_progress
```

```leanOutput progress (whitespace := lax)
@cycleUpdate_progress : ∀ {n : ℕ} (p : Params ℝ n),
  (Matrix.of p.W).IsSymm →
    (Matrix.of p.W).diag = 0 →
      ∀ (s : State n),
        cycleUpdate p s ≠ s →
          energy p (cycleUpdate p s) < energy p s ∨
            energy p (cycleUpdate p s) = energy p s ∧ pluses (cycleUpdate p s) > pluses s
```

The second case occurs, for instance, when all weights and thresholds are zero, so that every net
input ties with its threshold:

```lean (name := tieSetup)
-- Zero weights and thresholds force a tie at every
-- coordinate.
def zeroNet : Params Rat 2 where
  W := fun _ _ => 0
  θ := fun _ => 0

def tiedBefore : State 2 := fun _ => false
def tiedAfter : State 2 :=
  updateAt zeroNet tiedBefore 0
```

A tie resolves to `+1`, so the state changes:

```lean (name := tieState)
-- Updating a tied negative coordinate demonstrates the
-- convention that ties become positive.
#eval List.ofFn tiedBefore
#eval List.ofFn tiedAfter
```

```leanOutput tieState
[false, false]
```

```leanOutput tieState
[true, false]
```

Every term in the energy has a zero coefficient, so both energies are zero:

```lean (name := tieEnergy)
-- Every energy term vanishes here, even though the state
-- changes.
#eval energy zeroNet tiedBefore
#eval energy zeroNet tiedAfter
```

```leanOutput tieEnergy
0
```

```leanOutput tieEnergy
0
```

The energy is unchanged and the positive count increases:

```lean (name := tiePluses)
-- The positive count detects the progress that energy alone
-- misses in the tied update.
#eval pluses tiedBefore
#eval pluses tiedAfter
```

```leanOutput tiePluses
0
```

```leanOutput tiePluses
1
```

Under the other convention, a strict comparison sending ties to `-1`, this initial state would stay
fixed, but a positive neuron at a tie could change at equal energy, and the secondary measure would
have to count negative neurons instead. Keeping the previous activation on ties avoids tie-induced
changes altogether.

Ordered lexicographically, the pair

$$`\bigl(E(s),-\operatorname{pluses}(s)\bigr)`

therefore decreases whenever a sweep changes the state. Since `State n` is finite,
{src "TorchLean/NN/Models/Hopfield/Convergence.lean"}[`cycleUpdate_eq_self_of_cycle`] rules out
a nontrivial cycle of sweeps, and `exists_fixedPoint_le_card` gives a fixed point within at most
`Fintype.card (State n)` sweeps. `exists_fixedPoint_le_pow` states the same bound as $`2^n`. The
strict-decrease lemma, the exclusion of cycles and the two fixed-point bounds:

```lean (name := convergence)
-- Inspect the strict-update lemma and the finite bound on
-- repeated cyclic sweeps.
#check @energy_updateAt_lt_of_net_ne
#check @cycleUpdate_eq_self_of_cycle
#check @exists_fixedPoint_le_card
#check @exists_fixedPoint_le_pow
```

```leanOutput convergence (whitespace := lax)
@exists_fixedPoint_le_pow : ∀ {n : ℕ} (p : Params ℝ n),
  (Matrix.of p.W).IsSymm → (Matrix.of p.W).diag = 0 →
    ∀ (s0 : State n), ∃ m ≤ 2 ^ n, (cycleUpdate p)^[m + 1] s0 = (cycleUpdate p)^[m] s0
```

`(cycleUpdate p)^[m]` is Mathlib's notation for the `m`-fold iterate, so the conclusion says that
some index $`m\leq 2^n` has the property that one more sweep changes nothing. The `_le_card`
variant has `Fintype.card (State n)` in place of $`2^n` and is otherwise the same. It is the form
the proof produces, and the power form follows because `State n` has $`2^n` elements.

A decreasing real sequence need not reach its limit in finitely many steps. The argument terminates
because the energy and the count are evaluated on a finite set of states. Before a fixed point is
reached, a repeated state would close a cycle, contradicting the progress result, and there are only
$`2^n` Boolean states. The existential `∃ m ≤ 2 ^ n` supplies the stopping index, and the equality
compares successive iterates at that index. The theorem does not say that the fixed point is unique
or that every starting state reaches the same one.

These theorems cover asynchronous coordinate updates arranged into cyclic sweeps. They do not apply
to synchronous updates, stochastic schedules, continuous-state Hopfield layers such as the one of
{Informal.citet modernhopfield2021}[], or a floating-point kernel. Each of these needs its own
transition relation and energy argument.

## Hebbian Storage And Recall

As an associative memory, a Hopfield network stores a pattern $`\xi\in\{-1,+1\}^n` by the Hebbian
outer product

$$`W_{ij}=\xi_i\xi_j\ (i\neq j),
\qquad W_{ii}=0,
\qquad \theta=0,`

which is symmetric with zero diagonal, exactly the weight conditions of the convergence theorems.
The following rational example stores $`(+1,+1,-1,-1)` in four neurons:

```lean (name := hebbSetup)
-- Build the zero-diagonal outer product and a rational
-- sweep in increasing neuron order.
def xi : Fin 4 → Rat :=
  fun i => if i.val < 2 then 1 else -1

def hebbNet : Params Rat 4 where
  W := fun i j => if i = j then 0 else xi i * xi j
  θ := fun _ => 0

-- One cyclic sweep at `Rat` weights: the fold that
-- `cycleUpdate` performs, written out.
def sweepRat (s : State 4) : State 4 :=
  (List.finRange 4).foldl
    (fun s u => updateAt hebbNet s u) s

def pattern : State 4 := fun i => i.val < 2
def noisy : State 4 := fun i => i.val = 0
```

`noisy` differs from the stored pattern in one bit, and one sweep corrects it:

```lean (name := hebbRun)
-- Check whether one sweep corrects this particular one-bit
-- corruption.
#eval List.ofFn noisy
#eval List.ofFn (sweepRat noisy)
#eval List.ofFn (sweepRat noisy) == List.ofFn pattern
```

```leanOutput hebbRun
[true, false, false, false]
```

```leanOutput hebbRun
[true, true, false, false]
```

```leanOutput hebbRun
true
```

Here the energy decreases and the positive count also increases. The strict decrease alone already
gives progress; the count is needed only when the energy stays equal:

```lean (name := hebbEnergy)
-- Compare energy progress with the auxiliary count for the
-- stored pattern and noisy start.
#eval energy hebbNet noisy
#eval energy hebbNet pattern
#eval pluses noisy
#eval pluses (sweepRat noisy)
```

```leanOutput hebbEnergy
0
```

```leanOutput hebbEnergy
-6
```

```leanOutput hebbEnergy
1
```

```leanOutput hebbEnergy
2
```

For a single stored pattern the energy depends only on the overlap $`\xi\cdot x`. Since
$`\sum_{i,j}\xi_i\xi_jx_ix_j=(\xi\cdot x)^2` and the zero diagonal removes the $`n` self terms,

$$`E(s)=\frac{n-(\xi\cdot x)^2}{2}.`

With $`n=4`, the pattern itself has $`\xi\cdot x=4` and energy $`(4-16)/2=-6`, and `noisy` has
$`\xi\cdot x=2` and energy $`0`. The energy is smallest exactly when $`|\xi\cdot x|` is largest,
at $`x=\xi` and at $`x=-\xi`. For this zero-threshold, single-pattern network both are stable:

```lean (name := hebbComplement)
-- Test both the stored pattern and its complement for
-- stability under every coordinate update.
def complement : State 4 := fun i => ¬ (i.val < 2)

def stable (s : State 4) : Bool :=
  decide (∀ u : Fin 4, updateAt hebbNet s u = s)

#eval energy hebbNet complement
#eval stable pattern
#eval stable complement
```

```leanOutput hebbComplement
-6
```

```leanOutput hebbComplement
true
```

```leanOutput hebbComplement
true
```

`stable` decides `IsStable` from the specification: no single-coordinate update changes the state.
Since `State 4` has sixteen elements, we can enumerate every initial state and check where one sweep
takes it:

```lean (name := hebbBasins)
-- Enumerate all four-bit starts and count the two basins
-- after one sweep.
def allStates : List (State 4) :=
  (List.range 16).map fun k =>
    fun i : Fin 4 => (k / 2 ^ i.val) % 2 == 1

def basin (s : State 4) : List Bool :=
  List.ofFn (sweepRat s)

#eval allStates.all (fun s => stable (sweepRat s))
#eval (allStates.filter
  (fun s => basin s == List.ofFn pattern)).length
#eval (allStates.filter
  (fun s => basin s == List.ofFn complement)).length
```

```leanOutput hebbBasins
true
```

```leanOutput hebbBasins
8
```

```leanOutput hebbBasins
8
```

All sixteen states are at a fixed point after one sweep, and eight states reach each of the two
attractors. `exists_fixedPoint_le_pow` bounds the number of sweeps by $`2^n=16`. The bound counts
states because its proof uses only finiteness and lexicographic progress and does not analyze the
weights or the update order. A sharper bound for a family of networks would need that analysis.

`allStates` enumerates the whole four-bit state space, so the eight-eight split is exact. It is a
recall probability of one half only under a uniform distribution of initial states. A noise process
concentrated near the stored pattern can have a different recall probability with the same
dynamics.

Convergence and correct recall are different properties, and only the first is proved here. The
theorem guarantees that the sweep sequence stops, not where it stops: half of these starts recover
$`\xi` and half recover $`-\xi`, and a memory with several stored patterns also has spurious
mixture states.

## Cross-Talk Between Stored Patterns

A second pattern that differs from `xi` in one coordinate is stored by adding its outer product, as
the Hebbian rule prescribes:

```lean (name := crossTalk)
-- The correlated second pattern cancels every off-diagonal
-- connection to the last neuron.
/-- A second pattern, agreeing with `xi` except at the
last coordinate. -/
def xi2 : Fin 4 → Rat :=
  fun i => if i.val = 3 then 1 else xi i

def twoPatterns : Params Rat 4 where
  W := fun i j =>
    if i = j then 0 else xi i * xi j + xi2 i * xi2 j
  θ := fun _ => 0

def sweepWith (p : Params Rat 4) (s : State 4) : State 4 :=
  (List.finRange 4).foldl
    (fun s u => updateAt p s u) s

def stableWith (p : Params Rat 4) (s : State 4) : Bool :=
  decide (∀ u : Fin 4, updateAt p s u = s)

def pattern2 : State 4 :=
  fun i => i.val < 2 || i.val = 3

#eval (List.finRange 4).map fun i =>
  (List.finRange 4).map fun j => twoPatterns.W i j
```
```leanOutput crossTalk
[[0, 2, -2, 0], [2, 0, -2, 0], [-2, -2, 0, 0], [0, 0, 0, 0]]
```

The last row is zero because neuron `3` is the coordinate where the two patterns disagree, so its
two contributions $`\xi_3\xi_j` and $`\xi'_3\xi'_j` cancel for every other neuron `j`. Its net
input is therefore always zero, and with a zero threshold every update of neuron `3` is a tie that
sets its activation to `+1`.

Both stored patterns are still global energy minima. Row and column `3` vanish, so the energy does
not depend on the coordinate where the patterns disagree:

```lean (name := crossEnergy)
-- Compare minimum energy with coordinate stability. The
-- tie rule can distinguish equal-energy states.
#eval energy twoPatterns pattern
#eval energy twoPatterns pattern2
#eval stableWith twoPatterns pattern
#eval stableWith twoPatterns pattern2
#eval List.ofFn (sweepWith twoPatterns pattern)
```
```leanOutput crossEnergy
-6
```
```leanOutput crossEnergy
-6
```
```leanOutput crossEnergy
false
```
```leanOutput crossEnergy
true
```
```leanOutput crossEnergy
[true, true, false, true]
```

Both patterns have energy $`-6`, the minimum over all sixteen states, but only `pattern2` is a
fixed point. Started *at* the stored pattern `pattern`, the network moves to `pattern2` in one
sweep.

`twoPatterns` is symmetric with zero diagonal, so its real-valued counterpart satisfies the
hypotheses of `cycleUpdate_progress` and `exists_fixedPoint_le_pow`. Reaching a fixed point is
compatible with failing to recall a stored pattern. Enumerating the initial states shows the effect
of the tie rule on recall:

```lean (name := crossBasins)
-- Count convergence destinations and stable states
-- separately for the two-pattern memory.
#eval (allStates.filter (fun s =>
  List.ofFn (sweepWith twoPatterns s) ==
    List.ofFn pattern2)).length
#eval (allStates.filter (fun s =>
  stableWith twoPatterns (sweepWith twoPatterns s))).length
#eval (allStates.filter
  (stableWith twoPatterns)).length
```
```leanOutput crossBasins
12
```
```leanOutput crossBasins
16
```
```leanOutput crossBasins
2
```

Twelve of the sixteen starts end at `pattern2`, every start reaches a fixed point after one sweep,
and there are two fixed points in total. Of the four energy-minimizing states, the two with neuron
`3` negative change at a tie, and the two with neuron `3` positive stay fixed. The tie rule thus
determines which minima are stable, as well as the secondary measure of the convergence proof.

Here the cross-talk comes from an exactly zero row. Asymptotic capacity estimates for large networks
with random patterns say nothing about four neurons with deliberately correlated patterns. For this
network, the printed matrix and the exhaustive checks account for the failure.

## The Update In PyTorch

The same single-pattern update in PyTorch:

```
# Mutate coordinates in order so each neuron reads the
# preceding updates in the same sweep.
import torch

xi = torch.tensor([1., 1., -1., -1.])
W = torch.outer(xi, xi)
W.fill_diagonal_(0.)

x = torch.tensor([1., -1., -1., -1.])
for u in range(4):
    x[u] = 1.0 if W[u] @ x >= 0 else -1.0

assert torch.equal(x, xi)
```

The assertion checks one pattern from one start at one precision. The `#eval` above checks all
sixteen starts of the rational network, and `cycleUpdate_eq_self_of_cycle` excludes nontrivial
sweep cycles for every real symmetric zero-diagonal network of every size.

Two details of the loop correspond to assumptions of the theorems. It compares with `>=`, so ties
go to `+1`. With `>` it would still run and still pass this assertion, but the dynamics would change
at exactly the states where `pluses` is needed. And `x` is updated in place, so neuron `u` reads the
updates of the neurons before it in the same sweep, which is the asynchronous schedule the theorems
assume. The vectorized `x = torch.sign(W @ x)` reads the old state for every coordinate. That is a
synchronous update, which can oscillate, and it returns zero at a zero net input, unlike the tie
rule of the Boolean model. The schedule comparison below avoids zero net inputs for this reason.

## Symmetry And Update Schedules

The convergence theorems assume symmetric weights, a zero diagonal and a cyclic asynchronous
schedule. We drop symmetry first. With two neurons, `W 0 1 = 1` and `W 1 0 = -3`, neuron `0` is
excited by neuron `1` while neuron `1` is inhibited by neuron `0`:

```lean (name := asymRun)
-- Opposite signs across the off-diagonal entries
-- deliberately violate the symmetry premise.
def asymNet : Params Rat 2 where
  W := fun i j =>
    if i = j then 0
    else if i.val < j.val then 1 else -3
  θ := fun _ => 0

def sweep2 (p : Params Rat 2) (s : State 2) : State 2 :=
  (List.finRange 2).foldl
    (fun s u => updateAt p s u) s

def bothUp : State 2 := fun _ => true

#eval (List.range 5).map fun m =>
  List.ofFn ((sweep2 asymNet)^[m] bothUp)
```
```leanOutput asymRun (whitespace := lax)
[[true, true], [true, false], [false, true],
  [true, false], [false, true]]
```

The sweep sequence enters a two-cycle. Each sweep sets neuron `0` to the old value of neuron `1` and
then sets neuron `1` to the opposite of the new value of neuron `0`, so a fixed point would need the
two neurons to agree and to disagree. There is no fixed point, and the conclusion of
`exists_fixedPoint_le_pow` fails for this network. The single-coordinate energy inequality fails as
well:

```lean (name := asymEnergy)
-- Inspect the individual update where the asymmetric
-- network increases energy.
def asymMixed : State 2 := fun i => i.val = 0

#eval energy asymNet asymMixed
#eval energy asymNet (updateAt asymNet asymMixed 0)
```
```leanOutput asymEnergy
-1
```
```leanOutput asymEnergy
1
```

The energy increases from `-1` to `1`. The reason for the symmetry hypothesis is visible in the
arithmetic: the energy depends only on the symmetric part $`(W_{ij}+W_{ji})/2` of the weights,
while the update rule reads the raw row, and when the two differ an update can increase the energy.
In this example the energies at the ends of full sweeps never increase, so checking only sweep
boundaries would miss the failed single-coordinate inequality.

Next we keep symmetry and change only the schedule. Under the synchronous update
`x = torch.sign(W @ x)`, every neuron updates from the same old state, and on a symmetric network
with zero diagonal the iteration can cycle forever:

```lean (name := syncRun)
-- Keep weights and tie handling fixed while comparing
-- old-state and sequential updates.
def antiNet : Params Rat 2 where
  W := fun i j => if i = j then 0 else -1
  θ := fun _ => 0

/-- Every neuron reads the *old* state. The cyclic
asynchronous theorems do not cover this update. -/
def syncStep (p : Params Rat 2) (s : State 2) : State 2 :=
  fun u => decide (p.θ u ≤ net p s u)

#eval (List.range 4).map fun m =>
  List.ofFn ((syncStep antiNet)^[m] bothUp)
#eval (List.range 4).map fun m =>
  List.ofFn ((sweep2 antiNet)^[m] bothUp)
```
```leanOutput syncRun
[[true, true], [false, false], [true, true], [false, false]]
```
```leanOutput syncRun
[[true, true], [false, true], [false, true], [false, true]]
```

The network, the start and the tie rule are the same in both runs, and only the schedule differs.
Under the synchronous schedule both neurons flip at once and the state oscillates with period two,
while the asynchronous sweep reaches a fixed point in its first pass, because neuron `1` reads the
new value of neuron `0`. Synchronous Hopfield dynamics have their own theory, with a Lyapunov
function on pairs of consecutive states rather than on single states, and
`cycleUpdate_eq_self_of_cycle` proves none of it.

# Exact ReLU Network Algebra

The approximation constructions assemble larger networks from exact ReLU identities. In
{src "TorchLean/NN/UniversalApproximation/TensorInput.lean"}[`TensorInput`] we prove

$$`\operatorname{ReLU}(u)-\operatorname{ReLU}(-u)=u.`

In Lean:

```lean (name := reluBridge)
-- The exact identity recovers a signed value from its two
-- nonnegative ReLU parts.
#check @relu_sub_relu_neg
```

```leanOutput reluBridge (whitespace := lax)
relu_sub_relu_neg : ∀ (u : ℝ),
  TorchLean.Activation.relu u - TorchLean.Activation.relu (-u) = u
```

`TorchLean.Activation.relu` is the scalar ReLU of TorchLean's specification layers, the function
that `Tensor.relu` applies entrywise. Stating the identity for it lets the real-valued lemmas
compose with the MLP forward pass without a separate equivalence lemma. On the reals
`Activation.relu u` is `max u 0`, and one case split on the sign of the input proves the identity:

```lean
-- On either side of zero one hinge vanishes, leaving the
-- signed input after subtraction.
example (u : ℝ) : max u 0 - max (-u) 0 = u := by
  rcases le_total 0 u with h | h
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h),
      sub_zero]
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h),
      zero_sub, neg_neg]
```

`le_total 0 u` gives the two order relations, with equality included in both branches, so zero
needs no separate case. In each branch one hinge is `u` or `-u` and the other is zero, and each
rewrite names the order fact that selects an argument of `max`.

In floating point, one of the two operands of `Activation.relu u - Activation.relu (-u)` is always
an exact zero, so for finite IEEE values the result has the same numerical value as `u`, including
at zero. Whether the sign of zero is preserved bit for bit is a separate question:

```lean (name := reluFloat)
-- Compare numerical Float equality on these finite inputs.
-- This does not compare signed-zero bits.
def reluF (u : Float) : Float := max u 0.0

#eval reluF 2.5 - reluF (-2.5)
#eval List.map (fun u => reluF u - reluF (-u) == u)
  [0.0, 1.0e-45, -1.0e-45, 0.1, -3.5e37, 1.0e38]
```

```leanOutput reluFloat
2.500000
```

```leanOutput reluFloat
[true, true, true, true, true, true]
```

Lean's `Float` is binary64. The list covers zero, magnitudes that would be subnormal in binary32,
a decimal that no binary format stores exactly, and a magnitude near the binary32 maximum. The
comparisons use numerical equality: `x - 0` and `0 - x` are exact for every finite `x` in every
IEEE 754 format, so the identity holds in binary32 and binary16 for the same reason. The tests do
not establish a bitwise identity for signed zero or NaNs, and they do not extend the real theorem
to a backend without a refinement argument.

The identity lets a ReLU network carry an affine term exactly even though each hidden unit clips
negative values. Two units hold the positive and negative parts, and the difference of their
outputs recovers the term. `TensorInput` uses this for exact affine representation. The
multiplication theorem `relu_mul_box` in
{src "TorchLean/NN/UniversalApproximation/Product.lean"}[`Product`] approximates the product of two
inputs on a bounded box by lifting one approximation of $`u\mapsto u^2` along two ridge directions
and combining the outputs:

```lean (name := reluMul)
-- Inspect the bounded-domain hypotheses and the existential
-- pair of real network layers.
#check @relu_mul_box
```

```leanOutput reluMul (whitespace := lax)
@relu_mul_box : ∀ {M : ℝ},
  0 < M → ∀ ε > 0, ∃ hidDim l1 l2, ∀ x ∈ boxN 2 M, |mulFun x - mlpEval l1 l2 x| < ε
```

The hypothesis `0 < M` makes the box nondegenerate, and some bounded domain is necessary. A finite
ReLU network is piecewise affine with finitely many pieces, so it grows at most linearly, while
along the diagonal of $`\mathbb R^2` the product grows quadratically. No network approximates it
uniformly on the whole plane.

The construction reduces multiplication to two one-dimensional square approximations through
$`uv=((u+v)^2-(u-v)^2)/4`. If $`|u|,|v|\leq M`, both arguments of the square lie in $`[-2M,2M]`,
so one interval serves both approximants. The proof chooses each square approximation with error
below $`2\varepsilon`. The subtraction adds the two bounds, and the division by four leaves an error
below $`\varepsilon`. The resulting layers have input dimension two and output dimension one, and
`hidDim` is the width of the combined construction. This is how a scalar approximation lemma
becomes a component of a model with several input features.

As in the one-dimensional theorem, the order of the witnesses matters: the hidden dimension and the
two layers are chosen before the quantifier over inputs in `boxN 2 M`, so one network must meet the
error budget on the whole box. The quantitative hypotheses of the underlying one-dimensional
construction, and the distinction between existence, checkpoint verification and finite-precision
execution, are treated in {ref "approximation-theory"}[Approximation Theory].

# Causality Of State-Space Models

A recurrent sequence model should not revise an earlier output when later inputs arrive. For the
state-space recurrence

$$`h_{t+1}=A_t h_t+B_t x_t,\qquad
y_t=C_t h_{t+1}+D_t x_t,`

causality is a statement about prefixes, with no derivatives or probability involved:

$$`\operatorname{take}_{|xs|}
  \bigl(\operatorname{outputs}(\operatorname{run}(xs\mathbin{++}ys))\bigr)
=
\operatorname{outputs}(\operatorname{run}(xs)).`

Appending a suffix `ys` to the input leaves every output already produced for the prefix `xs`
unchanged.

{src "TorchLean/NN/StateSpace/Causality.lean"}[`StateSpace/Causality.lean`] proves this for two
specifications, following the selective state-space construction of {Informal.citet mamba2024}[]:

- `Dynamics.DiagonalSSM.projectedRun`, a diagonal core run on projected tokens with an optional
  gate. It covers `S4`, the diagonal case of the structured state space of
  {Informal.citet s4_2022}[], without the gate, and `Mamba.DiagonalBlock` with it.
- `Mamba.run`, the selective Mamba recurrence that `nn.mamba` runs, under the pure interpreter
  `Ops Id α`, including its carried convolution history.

For the selective recurrence, the statement covers both the recurrent state and the convolution
history. The following example states the prefix equality and proves it by the library theorem:

```lean (name := selective)
-- Both runs share the parameters and the starting state,
-- and only the future suffix is extended.
example {α : Type} [Storage α] [Context α]
    {inputWidth innerWidth stateWidth outputWidth
      kernelWidth : ℕ}
    (p : TorchLean.Mamba.Parameters (fun s => Tensor α s)
      inputWidth innerWidth stateWidth outputWidth
      kernelWidth)
    (state : TorchLean.Mamba.State (fun s => Tensor α s)
      innerWidth stateWidth)
    (xs ys : Array (Tensor α [inputWidth])) :
    (TorchLean.Mamba.run (m := Id) (α := α) p state
        (xs ++ ys)).snd.take xs.size =
      (TorchLean.Mamba.run (m := Id) (α := α) p state
        xs).snd :=
  TorchLean.Mamba.run_causal p state xs ys
```

The five dimensions are arbitrary natural numbers, and the scalar type needs only `Storage` and
`Context` instances, which provide the tensor representation and the operations of the model. The
statement therefore covers `Float`, `ℝ` and the opt-in scoped `Rat` context. The proof is the
library theorem applied to the explicit arguments, with the instance arguments in square brackets
supplied from the scalar type.

`run` returns the final state and an output array. The theorem compares output prefixes, not final
states, which may differ once the suffix has been processed. Both sides use the same `p` and
`state`. A comparison of runs from different starting states would be a different statement, since
earlier outputs depend on the starting state even though they cannot depend on a later suffix.

Under the pure interpreter, `run` is a scan of its one-token step (`Mamba.run_eq_scanArray`), and
the theorem instantiates the generic lemma `scanArray_append_outputs_take`. The proof uses only the
array fold laws: processing a suffix starts from the state reached by the prefix and appends its
outputs. No commutativity or exact-arithmetic assumption is needed, since causality depends on the
order of evaluation, not on algebraic rearrangement.

The causal convolution needs a window of recent inputs, so `Mamba.State` carries a newest-first
history alongside the recurrent state. The theorem holds from any state, so it covers a streaming
implementation that resumes with earlier inputs still in its convolution window. The chunk law
states that such a resumption gives the outputs of one long run:

```lean (name := history)
-- Running `xs`, then `ys` from the state `xs` reached, is
-- one run of `xs ++ ys`.
example {α : Type} [Storage α] [Context α]
    {inputWidth innerWidth stateWidth outputWidth
      kernelWidth : ℕ}
    (p : TorchLean.Mamba.Parameters (fun s => Tensor α s)
      inputWidth innerWidth stateWidth outputWidth
      kernelWidth)
    (state : TorchLean.Mamba.State (fun s => Tensor α s)
      innerWidth stateWidth)
    (xs ys : Array (Tensor α [inputWidth])) :
    TorchLean.Mamba.run (m := Id) (α := α) p state
        (xs ++ ys) =
      let first :=
        TorchLean.Mamba.run (m := Id) (α := α) p state xs
      let second :=
        TorchLean.Mamba.run (m := Id) (α := α) p first.1 ys
      (second.1, first.2 ++ second.2) :=
  TorchLean.Mamba.run_append p state xs ys
```

A streaming implementation that splits a sequence into chunks must therefore keep both the
recurrent state and the convolution history. Dropping or reordering the history changes the
starting configuration to which the theorem applies.

The reusable array argument lives in {src "TorchLean/NN/StateSpace/Scan.lean"}[`Scan`], which
proves append and prefix laws for state-threading scans. `Causality` instantiates it with the S4
and Mamba states and the convolution history. Neither module says anything about whether an
optimized selective-scan kernel refines the specification.

The two simpler specifications, with a smaller state, satisfy the same output equation, both as
instances of the one theorem about projected runs:

```lean (name := causality)
-- The smaller recurrent state gives the same prefix
-- equality for S4 and compact Mamba.
example {α : Type} [Storage α] [Context α]
    {inputDim stateDim outputDim : ℕ}
    (m : TorchLean.S4 α inputDim stateDim
      outputDim)
    (h0 : Tensor α [stateDim])
    (xs ys : Array (Tensor α [inputDim])) :
    (m.ssm.projectedRun m.inProj m.outProj none h0
        (xs ++ ys)).snd.take xs.size =
      (m.ssm.projectedRun m.inProj m.outProj none h0
        xs).snd :=
  TorchLean.Dynamics.DiagonalSSM.projectedRun_causal
    m.ssm m.inProj m.outProj none h0 xs ys

example {α : Type} [Storage α] [Context α]
    {inputDim stateDim outputDim : ℕ}
    (m : TorchLean.Mamba.DiagonalBlock α inputDim stateDim
      outputDim)
    (h0 : Tensor α [stateDim])
    (xs ys : Array (Tensor α [inputDim])) :
    (m.ssm.projectedRun m.inProj m.outProj (some m.gate) h0
        (xs ++ ys)).snd.take xs.size =
      (m.ssm.projectedRun m.inProj m.outProj (some m.gate)
        h0 xs).snd :=
  TorchLean.Dynamics.DiagonalSSM.projectedRun_causal
    m.ssm m.inProj m.outProj (some m.gate) h0 xs ys
```


The two equations have the same form, while the state shapes and the specification structures
differ. `S4` carries a single `[stateDim]` vector, `Mamba.DiagonalBlock` adds the sigmoid gate
projection on the readout and keeps the same state shape, and the selective recurrence above has a
state of shape `[innerWidth, stateWidth]` together with a history.

The prefix length in the statement is sharp: the next output may depend on the first token of the
suffix. Take an S4 block with one channel, `A = B = C = 1`, `D = 0` and unit projections. Its state
accumulates the inputs, so output `t` is the running total of tokens `0` through `t`.

```lean (name := boundary)
-- Use a running sum so the first suffix-dependent output
-- can be read directly from the numbers.
open TorchLean.Tensor (ofFn full getScalar)

-- One channel with `A = B = C = 1`, `D = 0`, so the state
-- just accumulates and output `t` is the running total.
def one1 : Tensor Float [1] := ofFn (fun _ => 1.0)
def zero1 : Tensor Float [1] := ofFn (fun _ => 0.0)

def accumS4 : TorchLean.S4 Float 1 1 1 :=
  { inProj := full _ 1.0
    outProj := full _ 1.0
    ssm := { A := one1, B := one1, C := one1, D := zero1 } }

def tok (v : Float) : Tensor Float [1] := ofFn (fun _ => v)

/-- The prefix `xs` of the causality statement. -/
def xsToks : Array (Tensor Float [1]) := #[tok 1.0, tok 2.0]

/-- Outputs of `xsToks ++ ys`, read back as plain floats. -/
def outs (ys : Array (Tensor Float [1])) : Array Float :=
  (accumS4.ssm.projectedRun accumS4.inProj accumS4.outProj
      none (tok 0.0) (xsToks ++ ys)).snd.map
    (fun y => getScalar y 0)

#eval outs #[tok 5.0]
#eval outs #[tok 9.0]
#eval (outs #[]).take 2 == (outs #[tok 5.0]).take 2
#eval (outs #[tok 5.0]).take 3 == (outs #[tok 9.0]).take 3
```

```leanOutput boundary
#[1.000000, 3.000000, 8.000000]
```

```leanOutput boundary
#[1.000000, 3.000000, 12.000000]
```

```leanOutput boundary
true
```

```leanOutput boundary
false
```

Both continuations share the prefix `#[1.0, 2.0]`, and their first two outputs agree (`1.0` and
`1.0 + 2.0`). The third does not: `1 + 2 + 5 = 8` against `1 + 2 + 9 = 12`. So `.take 2`, which is
`.take xs.size`, matches the prefix-only run, while `.take 3` differs between the two
continuations. Output `xs.size`, counting from zero, is the first output that may depend on the
suffix, and the equality cannot be extended by one position.

## Causality Tests In PyTorch

The corresponding PyTorch test compares a prefix-only run with the start of a longer run:

```
# Compare outputs for one shared prefix under the same model
# and starting configuration.
t = 8
y_short = model(x[:, :t])
y_long = model(x)
torch.testing.assert_close(y_long[:, :t], y_short)
```

The PyTorch test checks approximate agreement for one `x`, one `t` and one set of weights. The Lean
statement quantifies over every input array, every suffix, every initial state and every scalar
type with a `Context` instance.

It is also an exact equality, with no tolerance. Causality is an equality of prefixes, and it holds
whatever rounding the arithmetic performs: the first `xs.size` outputs are computed before `ys` is
read, so appending `ys` cannot change them. This is why the causality theorem is polymorphic in the
scalar, while the approximation results are stated over the reals or over the rounding model of a
floating-point format.

# Scope Of The Results

The three developments prove different kinds of properties:

:::table +header
*
  * Development
  * Proved object
  * Not established by that theorem
*
  * Hopfield
  * finite real-valued energy and cyclic asynchronous dynamics
  * floating execution or convergence under arbitrary update schedules
*
  * ReLU approximation
  * existence of real MLP parameters with uniform error
  * training convergence or binary32 error
*
  * Mamba/S4
  * prefix preservation of spec-level array runners
  * equality with a particular fused scan kernel
:::

The Hopfield examples run over `Rat`, while the energy theorems are stated over `ℝ`. The causality
theorems hold over any scalar with a `Context`, but relating a backend kernel to the specification
runner needs a separate refinement theorem. The ReLU theorems construct real-valued layers, and
quantization and rounded execution need the finite-precision results of
{ref "approximation-theory"}[Approximation Theory]. A backend proof can use these results once it
establishes that the executable operation implements the specification, with any arithmetic error
accounted for.

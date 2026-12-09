/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import TorchLean.NN.RL
public import TorchLean.NN.RL.Environment
public import TorchLean.Tensor.ArgMax

/-!
# Discounted MDPs

One discounted MDP interface for every kind of transition. `RL.MDP α S A T` has states `S`,
actions `A`, rewards and a discount in the scalar `α`, and from each state-action pair a
transition in `T`. The states, the actions and the transitions may lie in any universes, each its
own. The law `TransitionLaw T S α` of a transition gives the expected value of a
next-state value function, and three laws cover TorchLean's models:

- a deterministic successor, `T = S`: the value at the successor. It needs nothing of `α`, so
  the Bellman operators of a deterministic MDP need only `+` and `*` and run on `Float`;
- a finite probability row, `T = Tensor α [n]` over `S = Fin n`: the sum of the probabilities
  times the values, exact over `ℚ`;
- a measure on a measurable state space, `T = Measure S` at `α = ℝ`: mathlib's Bochner integral,
  which is 0 for a function that is not integrable. With the next state $n$ drawn with
  probability $2^{-(n+1)}$ and $v(n) = 2^n$ the expectation diverges, and `expectedNextValue`
  returns 0. The Bellman theorems take bounded measurable value functions, which a probability
  measure always integrates.

`actionValue`, `bellmanPolicy` and `bellmanMax` are defined once over the law. Over a finite state
space `Fin n` and finite actions `Fin m`, value tables are tensors (`ValueFunction`), `onTable`
applies an operator on value functions to a table, and `greedyPolicy`, `valueIteration`,
`policyEvaluation` and `policyIteration` run on any law. `TorchLean.NN.RL.MDP.Bellman` states the
hypotheses of the theory (`MDP.LawfulTransition` for the one-step bounds, `MDP.Valid` for the fixed
points), proves them for the three laws, and proves the contraction, fixed-point, convergence and
optimality theorems once.

We wrote it by hand from Sutton and Barto's three-argument form of the dynamics: the transition
is their $p(\mathord{\cdot} \mid s, a)$ of (3.4) and `reward s a` the expected reward $r(s, a)$
of (3.5). The terminal flag belongs to the pair `(s, a)`, and a terminal pair's action value is
its reward with no expected next value added (`RL.discountedBackup`). An MDP has no truncation: a
time limit cuts a run of the MDP, not the MDP, so a step cut off by one still bootstraps from the
next state. `toEnv` views a deterministic MDP as an environment and takes such a cutoff as a
separate predicate on `(s, a)`, which sets a step's `truncated` flag and leaves the MDP unchanged.
`toRows` writes a deterministic MDP on `Fin n` with one-hot probability rows, which keep its
expected next values and action values (`expectedNextValue_toRows`, `actionValue_toRows`).
Policies are deterministic, so `bellmanPolicy` reads one action per state where their Bellman
equation averages over $\pi(a \mid s)$. `bellmanMax` takes its maximum with `Finset.sup'`, which
needs a nonempty finite action space and a linear order on the scalars.

References:

- Bellman, *Dynamic Programming* (Princeton University Press, 1957)
- Puterman, *Markov Decision Processes: Discrete Stochastic Dynamic Programming* (Wiley, 1994),
  Chapter 6: https://doi.org/10.1002/9780470316887
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
  Chapter 3, eqs. (3.2) to (3.5) for the dynamics and (3.14) for the Bellman equation, and
  Chapter 4 for policy evaluation, policy iteration and value iteration:
  http://incompleteideas.net/book/the-book-2nd.html
- Howard, *Dynamic Programming and Markov Processes* (MIT Press, 1960), for policy iteration
- mathlib: `MeasureTheory.Measure` and the Bochner integral in
  `Mathlib/MeasureTheory/Integral/Bochner/Basic.lean`.
- Gymnasium and TorchRL are runtime reference points. The file defines the pure MDP semantics
  and models no replay buffers or collectors: https://pytorch.org/rl/
-/

@[expose] public section

namespace TorchLean
namespace RL

open MeasureTheory TorchLean.Tensor

universe u v w

/-- A transition law: `expect t values` is the expected value of `values` at the next state that
the transition `t` describes. -/
class TransitionLaw (T : Type u) (S : Type v) (α : Type w) where
  /-- The expected value of a next-state value function. -/
  expect : T → (S → α) → α

/-- A deterministic successor: the expected value is the value at the successor. -/
instance (priority := low) TransitionLaw.deterministic {S : Type u} {α : Type v} :
    TransitionLaw S S α where
  expect next values := values next

/-- A finite probability row over `Fin n`: the expected value is the sum of the probabilities
times the values. -/
instance TransitionLaw.row {α : Type} [Storage α] [AddCommMonoid α] [Mul α] {n : Nat} :
    TransitionLaw (Tensor α [n]) (Fin n) α where
  expect row values := ∑ next, Tensor.getScalar row next * values next

/-- A measure on the next states: the expected value is the Bochner integral. -/
noncomputable instance TransitionLaw.measure {S : Type u} [MeasurableSpace S] :
    TransitionLaw (Measure S) S ℝ where
  expect μ values := ∫ next, values next ∂μ

/-- Discounted MDP: from state `s` under action `a` a step earns `reward s a`, ends the episode
if `terminated s a`, and otherwise moves by the transition `transition s a`, whose law
`TransitionLaw T S α` gives expected next values. -/
structure MDP (α : Type) (S : Type u) (A : Type v) (T : Type w) where
  /-- Canonical reset state. -/
  initialState : S
  /-- The transition from `(s, a)`: the successor, a probability row or a measure. -/
  transition : S → A → T
  /-- Immediate reward `r(s, a)`. -/
  reward : S → A → α
  /-- Task-defined terminal flag for `(s, a)`. -/
  terminated : S → A → Bool := fun _ _ => false
  /-- Discount factor. -/
  discount : α

/-- Value table over the finite state space `Fin nStates`. -/
abbrev ValueFunction (α : Type) [Storage α] (nStates : Nat) :=
  Tensor α [nStates]

/-- Deterministic policy over the finite state and action spaces `Fin nStates` and
`Fin nActions`. -/
abbrev Policy (nStates nActions : Nat) := Fin nStates → Fin nActions

namespace MDP

variable {α : Type} {S : Type u} {A : Type v} {T : Type w} {n : Nat}

/-- Expected next-state value $\mathbb{E}[v(s_{t+1}) \mid s_t = s, a_t = a]$. -/
def expectedNextValue [TransitionLaw T S α] (mdp : MDP α S A T) (values : S → α) (state : S)
    (action : A) : α :=
  TransitionLaw.expect (mdp.transition state action) values

/-- The expected next value of a deterministic MDP is the value of the successor. -/
@[simp] theorem expectedNextValue_deterministic (mdp : MDP α S A S) (values : S → α) (state : S)
    (action : A) :
    mdp.expectedNextValue values state action = values (mdp.transition state action) :=
  rfl

/-- The expected next value of an MDP with probability rows is the sum of the probabilities times
the values. -/
@[simp] theorem expectedNextValue_row [Storage α] [AddCommMonoid α] [Mul α]
    (mdp : MDP α (Fin n) A (Tensor α [n])) (values : Fin n → α) (state : Fin n) (action : A) :
    mdp.expectedNextValue values state action =
      ∑ next, Tensor.getScalar (mdp.transition state action) next * values next :=
  rfl

/-- The expected next value of an MDP with measures is the integral of the values. -/
@[simp] theorem expectedNextValue_measure [MeasurableSpace S] (mdp : MDP ℝ S A (Measure S))
    (values : S → ℝ) (state : S) (action : A) :
    mdp.expectedNextValue values state action =
      ∫ next, values next ∂(mdp.transition state action) :=
  rfl

/-- Bellman state-action value induced by a candidate value function. -/
def actionValue [Add α] [Mul α] [TransitionLaw T S α] (mdp : MDP α S A T) (values : S → α)
    (state : S) (action : A) : α :=
  discountedBackup (mdp.reward state action) mdp.discount
    (mdp.expectedNextValue values state action) (mdp.terminated state action)

/-- Bellman expectation operator of a deterministic policy. -/
def bellmanPolicy [Add α] [Mul α] [TransitionLaw T S α] (mdp : MDP α S A T) (policy : S → A)
    (values : S → α) : S → α :=
  fun state => mdp.actionValue values state (policy state)

/-- Bellman optimality operator over a nonempty finite action space. -/
def bellmanMax [Add α] [Mul α] [LinearOrder α] [TransitionLaw T S α] [Fintype A] [Nonempty A]
    (mdp : MDP α S A T) (values : S → α) : S → α :=
  fun state => (Finset.univ : Finset A).sup' Finset.univ_nonempty (mdp.actionValue values state)

/-- A deterministic MDP as a Gym-style environment whose observations are the states. The step
from `state` under `action` is terminated where `mdp.terminated state action` holds and truncated
where `truncated state action` does, an external cutoff such as a time limit on a self-loop. The
cutoff ends the episode but is not part of the MDP: `actionValue` reads only `terminated`, so the
targets of a truncated step still bootstrap from its successor. By default no step is truncated. -/
def toEnv (mdp : MDP α S A S) (truncated : S → A → Bool := fun _ _ => false) : Env S A S α where
  initialState := mdp.initialState
  observe := id
  step state action :=
    { state := mdp.transition state action
      reward := mdp.reward state action
      terminated := mdp.terminated state action
      truncated := truncated state action }

/-- A deterministic MDP on `Fin n` with each successor written as its one-hot probability row. -/
def toRows [Storage α] [Zero α] [One α] (mdp : MDP α (Fin n) A (Fin n)) :
    MDP α (Fin n) A (Tensor α [n]) :=
  { mdp with
    transition := fun state action => Tensor.oneHot n (.scalar (mdp.transition state action)) }

/-- The row of `toRows` is `1` at the successor and `0` elsewhere. -/
@[simp] theorem getScalar_toRows_transition [Storage α] [Zero α] [One α]
    (mdp : MDP α (Fin n) A (Fin n)) (state : Fin n) (action : A) (next : Fin n) :
    Tensor.getScalar (mdp.toRows.transition state action) next =
      if next = mdp.transition state action then 1 else 0 := by
  simp [toRows]

/-- The expected next value under the one-hot rows of `toRows` is the value of the successor. -/
theorem expectedNextValue_toRows [Storage α] [NonAssocSemiring α] (mdp : MDP α (Fin n) A (Fin n))
    (values : Fin n → α) (state : Fin n) (action : A) :
    mdp.toRows.expectedNextValue values state action =
      mdp.expectedNextValue values state action := by
  simp [expectedNextValue_row]

/-- `toRows` keeps every action value of a deterministic MDP on `Fin n`. -/
theorem actionValue_toRows [Storage α] [NonAssocSemiring α] (mdp : MDP α (Fin n) A (Fin n))
    (values : Fin n → α) (state : Fin n) (action : A) :
    mdp.toRows.actionValue values state action = mdp.actionValue values state action := by
  simp only [actionValue, expectedNextValue_toRows]
  rfl

/-!
## Dynamic Programming

Greedy policies, value iteration and policy iteration (Sutton and Barto, Sections 4.1 to 4.4)
over a finite action space `Fin m`, on value tables for the finite state space `Fin n`. The greedy
policy takes the first largest `actionValue` through `Tensor.argmax`, so value iteration needs
only `>` on the scalars and runs on `Float`. At `ℝ` its backup is `bellmanMax`
(`MDP.bellmanPolicy_greedyPolicy` in `TorchLean.NN.RL.MDP.Bellman`), where its convergence and
the optimality of a stable policy are proved.
-/

/-- An operator on value functions over `Fin n`, read on value tables: the table of `op` at the
values of `values`. -/
def onTable [Storage α] {n : Nat} (op : (Fin n → α) → Fin n → α) (values : ValueFunction α n) :
    ValueFunction α n :=
  Tensor.ofFn (op (Tensor.getScalar values))

/-- The greedy policy of a value function: at each state, the action with the largest
`actionValue`, the lowest such index on ties (`Tensor.argmax`). -/
def greedyPolicy [Storage α] [Add α] [Mul α] [BEq α] [LT α]
    [DecidableRel ((· > ·) : α → α → Prop)] [TransitionLaw T S α] {m : Nat} [NeZero m]
    (mdp : MDP α S (Fin m) T) (values : S → α) : S → Fin m := fun state =>
  (Tensor.argmax (Tensor.ofFn (mdp.actionValue values state)) ⟨0, Nat.one_pos⟩ false
    (Nat.pos_of_neZero m)).item

/-- Value iteration, Sutton and Barto (4.10): `iterations` backups of each state by its greedy
action, which at `ℝ` are `iterations` applications of `bellmanMax`
(`MDP.getScalar_valueIteration`). -/
def valueIteration [Storage α] [Add α] [Mul α] [BEq α] [LT α]
    [DecidableRel ((· > ·) : α → α → Prop)] [TransitionLaw T (Fin n) α] {m : Nat} [NeZero m]
    (mdp : MDP α (Fin n) (Fin m) T) (values : ValueFunction α n) (iterations : Nat) :
    ValueFunction α n :=
  (onTable fun values => mdp.bellmanPolicy (mdp.greedyPolicy values) values)^[iterations] values

/-- Iterative policy evaluation, Sutton and Barto Section 4.1: `iterations` applications of the
Bellman operator of `policy`, starting from `values`. -/
def policyEvaluation [Storage α] [Add α] [Mul α] [TransitionLaw T (Fin n) α]
    (mdp : MDP α (Fin n) A T) (policy : Fin n → A) (values : ValueFunction α n)
    (iterations : Nat) : ValueFunction α n :=
  (onTable (mdp.bellmanPolicy policy))^[iterations] values

/-- Policy iteration, Sutton and Barto Section 4.3, with `evaluationSteps` sweeps of
`policyEvaluation` per round, the modified policy iteration of Puterman Section 6.5. A round
evaluates `policy` from the current table and replaces it by the greedy policy of the result. The
iteration stops when that greedy policy is `policy` itself and one more sweep of `policy`'s Bellman
operator leaves every entry of the table unchanged (by `==`), or after `rounds` rounds, and returns
the last policy with its evaluated table. These are the two hypotheses `hgreedy` and `hfix` of
`MDP.eq_fixedPoint_of_greedyPolicy_eq`, under which the table is optimal. A greedy policy alone
does not suffice: a table that `evaluationSteps` sweeps have not yet carried to `policy`'s fixed
point can make a suboptimal `policy` look greedy. -/
def policyIteration [Storage α] [Add α] [Mul α] [BEq α] [LT α]
    [DecidableRel ((· > ·) : α → α → Prop)] [TransitionLaw T (Fin n) α] {m : Nat} [NeZero m]
    (mdp : MDP α (Fin n) (Fin m) T) (policy : Policy n m) (values : ValueFunction α n)
    (evaluationSteps rounds : Nat) : Policy n m × ValueFunction α n :=
  match rounds with
  | 0 => (policy, values)
  | rounds + 1 =>
    let values := mdp.policyEvaluation policy values evaluationSteps
    let improved := mdp.greedyPolicy (Tensor.getScalar values)
    let stable := (List.finRange n).all fun state =>
      mdp.bellmanPolicy policy (Tensor.getScalar values) state == Tensor.getScalar values state
    if improved = policy ∧ stable then (policy, values)
    else mdp.policyIteration improved values evaluationSteps rounds

end MDP
end RL
end TorchLean

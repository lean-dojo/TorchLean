/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.MDP
public import TorchLean.NN.RL.ValueLearning
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Random

/-!
# Tabular Reinforcement Learning

Typed, total update rules for classic finite-state, finite-action RL: TD(0) state-value
learning, SARSA, Expected SARSA, Q-learning and Double Q-learning. Pick the bootstrap target with
the matching rule (TD(0) applies `RL.discountedBackup` to `V(s')`), then apply `update` at a
tensor coordinate. One update serves state-value vectors, Q-tables and higher-dimensional value
tensors. The targets go through `RL.discountedBackup`, so a terminal step (`done`) gives the
reward alone.

We wrote the rules by hand from Sutton and Barto. `update` is their incremental step (2.4), and
with the matching target it gives TD(0) (6.2), Sarsa (6.7), Q-learning (6.8), Expected Sarsa
(6.9) and Double Q-learning (6.10). `doubleQTarget` is the target in the `UPDATE(A)` branch of
van Hasselt's Algorithm 1 when the selector is $Q^A$. Ties in `greedy?` and in the Double Q pick
go to the lowest action index, through `Tensor.argmax`. The step size is an argument of each call,
so a per-pair rate $\alpha(s,a)$ is the caller's to keep.

`train` runs the four control rules from experience on any deterministic MDP with finite states
and a nonempty finite action space, at any scalar.

Primary references:

- Sutton, "Learning to Predict by the Methods of Temporal Differences" (1988), Machine Learning
  3(1):9-44: https://doi.org/10.1023/A:1022633531479
- Rummery and Niranjan, "On-line Q-learning using connectionist systems" (1994), Cambridge
  University Engineering Department, CUED/F-INFENG/TR 166 (SARSA precursor):
  https://mi.eng.cam.ac.uk/reports/svr-ftp/auto-pdf/rummery_tr166.pdf
- Sutton, "Generalization in Reinforcement Learning: Successful Examples Using Sparse Coarse Coding"
  (1996), Advances in Neural Information Processing Systems 8, pp. 1038-1044, Figure 1 (SARSA /
  function approximation example): http://incompleteideas.net/papers/sutton-96.pdf
- Watkins and Dayan, "Q-learning" (1992), Machine Learning 8(3-4):279-292:
  https://doi.org/10.1007/BF00992698
- van Hasselt, "Double Q-learning" (2010), Advances in Neural Information Processing Systems 23,
  pp. 2613-2621, Algorithm 1:
  https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html
  (author manuscript: https://ir.cwi.nl/pub/16889)
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
  Sections 2.4 and 6.1 to 6.7: http://incompleteideas.net/book/the-book-2nd.html
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Tabular

open Tensor
open FloatLib.Numerics (MathFunctions)

/-- Move one tensor entry toward a supplied target by `stepSize`, evaluated in the order
`current + stepSize * (target - current)`.

The target rule picks the algorithm, and the update is the same for every table shape. For Double
Q-learning, update either table with a target that uses it as the selector and the other table as
the evaluator.
-/
def update {α : Type} [Storage α] [Storage.Update α] [Add α] [Sub α] [Mul α]
    {shape : Shape} (values : Tensor α shape) (coordinate : shape.Coord)
    (target stepSize : α) : Tensor α shape :=
  let current := values coordinate
  Tensor.set values coordinate (current + stepSize * (target - current))

variable {α : Type} [Storage α] [Context α]

/-- Greedy action at a state, if the action space is nonempty. -/
def greedy? {nStates nActions : Nat} (q : Tensor α [nStates, nActions])
    (state : Fin nStates) : Option (Fin nActions) :=
  if h : 0 < nActions then
    some (Tensor.argmax (Tensor.unstack q state) ⟨0, Nat.one_pos⟩ false h).item
  else none

/-- Policy-weighted action value `Σ_a π(a) Q(s, a)`. The weights are not normalized. -/
def expectation {nStates nActions : Nat}
    (q : Tensor α [nStates, nActions])
    (state : Fin nStates)
    (policy : Tensor α [nActions]) : α :=
  Tensor.sum (Tensor.unstack q state * policy)

/-- SARSA target `r + γ Q(s', a')`. -/
def sarsaTarget {nStates nActions : Nat} (q : Tensor α [nStates, nActions])
    (nextState : Fin nStates) (nextAction : Fin nActions) (reward gamma : α)
    (done : Bool := false) : α :=
  RL.discountedBackup (α := α) reward gamma (get2 q nextState nextAction) done

/-- Expected SARSA target
`r + γ * E_{a' ~ π(.|s')}[Q(s', a')]`. -/
def expectedSarsaTarget {nStates nActions : Nat}
    (q : Tensor α [nStates, nActions])
    (nextState : Fin nStates) (nextPolicy : Tensor α [nActions])
    (reward gamma : α) (done : Bool := false) : α :=
  RL.discountedBackup (α := α) reward gamma
    (expectation (α := α) q nextState nextPolicy) done

/-- Q-learning target `r + γ max_a Q(s', a)`: the DQN target on the table row of `nextState`. -/
def qLearningTarget {nStates nActions : Nat} (q : Tensor α [nStates, nActions])
    (nextState : Fin nStates) (reward gamma : α) (done : Bool := false) : α :=
  ValueLearning.dqnTarget (α := α) reward gamma done (Tensor.unstack q nextState)

/-- Double Q-learning target: the Double DQN target with the `selector` row choosing the greedy
action and the `evaluator` row valuing it. -/
def doubleQTarget {nStates nActions : Nat}
    (selector evaluator : Tensor α [nStates, nActions])
    (nextState : Fin nStates) (reward gamma : α) (done : Bool := false) : α :=
  ValueLearning.dqnTarget (α := α) reward gamma done (Tensor.unstack evaluator nextState)
    (online := some (Tensor.unstack selector nextState))

/-!
## Learning From Experience

`train` runs one of the four control rules on a deterministic MDP over the finite states `Fin n`
and actions `Fin m`, at any scalar. It reads the MDP only through its steps, so it learns as
Sutton and Barto's control algorithms do, from experience with no model. Each rule keeps a table
`Q` (two for Double Q-learning) starting at zero, behaves ε-greedily on it (on the sum of the two
tables for Double Q-learning, van Hasselt 2010, Algorithm 1), ties to the lowest action, and moves
one entry per step by `update` toward its target:

- Q-learning: `qLearningTarget`, `r + γ max_a Q(s', a)` (Sutton and Barto 6.8);
- SARSA: `sarsaTarget` at the next action taken, `r + γ Q(s', a')` (6.7), whose draw comes before
  the update;
- Expected SARSA: `expectedSarsaTarget` under the ε-greedy policy at `s'` (6.9);
- Double Q-learning: a fair coin picks the table to move, with `doubleQTarget` selecting by it and
  evaluating by the other.

Each episode starts at the initial state and lasts until a terminal step or `maxSteps` steps. The
draws of global step `t` are entries of `Random.keyOf seed t`: entries `0` and `1` the action at
the state of the step, `2` and `3` the action at the next state, and `4` the coin.
-/

/-- The control rules of `train`. -/
inductive Rule where
  /-- Q-learning, Watkins and Dayan. -/
  | qLearning
  /-- SARSA, Rummery and Niranjan. -/
  | sarsa
  /-- Expected SARSA, Sutton and Barto 6.6. -/
  | expectedSarsa
  /-- Double Q-learning, van Hasselt. -/
  | doubleQ
deriving Repr, DecidableEq, Inhabited

/-- The name of a rule. -/
def Rule.name : Rule → String
  | .qLearning => "Q-learning"
  | .sarsa => "SARSA"
  | .expectedSarsa => "Expected SARSA"
  | .doubleQ => "Double Q-learning"

/-- The four rules. -/
def rules : List Rule := [.qLearning, .sarsa, .expectedSarsa, .doubleQ]

/-- The settings of a run. -/
structure Config (α : Type) where
  /-- The step size. -/
  stepSize : α
  /-- The exploration rate ε. -/
  epsilon : α
  /-- The number of episodes. -/
  episodes : Nat
  /-- The largest number of steps of an episode. -/
  maxSteps : Nat
  /-- An episode takes at least one step, so it has a mean TD error. -/
  maxSteps_pos : 0 < maxSteps := by decide

/-- The state of a run: the tables and the global step counter. -/
structure State (α : Type) [Storage α] (n m : Nat) where
  /-- The table (`Q^A` for Double Q-learning). -/
  q : Tensor α [n, m]
  /-- The second table of Double Q-learning. -/
  other : Tensor α [n, m]
  /-- The global step counter, the key of the draws. -/
  step : Nat := 0

variable {n m : Nat} [NeZero m]

/-- The zero tables at step `0`. -/
def State.zero : State α n m :=
  let zeros : Tensor α [n, m] := Tensor.stackLeading fun _ => Tensor.ofFn fun _ => 0
  { q := zeros, other := zeros }

/-- The table the behaviour is greedy on. -/
def State.behavior (rule : Rule) (s : State α n m) : Tensor α [n, m] :=
  if rule = .doubleQ then s.q + s.other else s.q

/-- The greedy policy of a table, ties to the lowest action. -/
def greedy (q : Tensor α [n, m]) : Fin n → Fin m :=
  fun state => (greedy? q state).getD 0

/-- The ε-greedy distribution of `q` at `state`. -/
def epsilonGreedy (epsilon : α) (q : Tensor α [n, m]) (state : Fin n) : Tensor α [m] :=
  let best := greedy q state
  Tensor.ofFn fun a => epsilon / (m : α) + if a = best then 1 - epsilon else 0

/-- The ε-greedy action of `q` at `state` from the entries `2 i` and `2 i + 1` of `key`. -/
def act (epsilon : α) (q : Tensor α [n, m]) (state : Fin n) (key : UInt64) (i : Nat) : Fin m :=
  let u : α := Random.sampleUnit (Random.sampleNat key (2 * i)) ((2 : Nat) ^ 32)
  if epsilon > u then ⟨Random.sampleNat key (2 * i + 1) % m, Nat.mod_lt _ (Nat.pos_of_neZero m)⟩
  else greedy q state

variable [Storage.Update α]

/-- Run one episode of `rule` on `mdp` and return the new state and the mean absolute TD error of
its steps, of which there is at least one (`Config.maxSteps_pos`). -/
def episode (mdp : MDP α (Fin n) (Fin m) (Fin n)) (rule : Rule) (config : Config α) (seed : Nat)
    (s : State α n m) : State α n m × α := Id.run do
  let mut s := s
  let mut state := mdp.initialState
  let mut action := act config.epsilon (s.behavior rule) state (Random.keyOf seed s.step) 0
  let mut total : α := 0
  let mut count : Nat := 0
  for _ in [0:config.maxSteps] do
    let key := Random.keyOf seed s.step
    let next := mdp.transition state action
    let reward := mdp.reward state action
    let done := mdp.terminated state action
    -- SARSA bootstraps from the action it takes next; the draw comes before the update.
    let nextAction := act config.epsilon (s.behavior rule) next key 1
    -- Double Q-learning moves `Q^A` on an even draw and `Q^B` on an odd one.
    let moveOther := rule = .doubleQ ∧ Random.sampleNat key 4 % 2 = 1
    let coordinate : Shape.Coord [n, m] := (state, action, ())
    let (table, target) : Tensor α [n, m] × α := match rule with
      | .qLearning => (s.q, qLearningTarget s.q next reward mdp.discount done)
      | .sarsa => (s.q, sarsaTarget s.q next nextAction reward mdp.discount done)
      | .expectedSarsa =>
          (s.q, expectedSarsaTarget s.q next (epsilonGreedy config.epsilon s.q next) reward
            mdp.discount done)
      | .doubleQ =>
          if moveOther then (s.other, doubleQTarget s.other s.q next reward mdp.discount done)
          else (s.q, doubleQTarget s.q s.other next reward mdp.discount done)
    total := total + MathFunctions.abs (target - table coordinate)
    count := count + 1
    let moved := update table coordinate target config.stepSize
    let step := s.step + 1
    s := if moveOther then { s with other := moved, step } else { s with q := moved, step }
    if done then break
    state := next
    action := if rule = .sarsa then nextAction
      else act config.epsilon (s.behavior rule) state (Random.keyOf seed step) 0
  return (s, total / (count : α))

/-- Run `config.episodes` episodes of `rule` on `mdp` from zero tables with seed `seed`: the final
state and the mean absolute TD error of every episode. -/
def train (mdp : MDP α (Fin n) (Fin m) (Fin n)) (rule : Rule) (config : Config α) (seed : Nat) :
    State α n m × Array α := Id.run do
  let mut s : State α n m := .zero
  let mut errors : Array α := #[]
  for _ in [0:config.episodes] do
    let (next, error) := episode mdp rule config seed s
    s := next
    errors := errors.push error
  return (s, errors)

end Tabular
end RL
end TorchLean

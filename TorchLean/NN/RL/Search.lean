/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL
public import TorchLean.NN.RL.Bandits
public import TorchLean.NN.RL.Environment
public import TorchLean.Tensor.Random.Gamma

/-!
# Monte Carlo Tree Search

One Monte Carlo tree search, `Search.run`, serves UCT and the search of AlphaZero. They differ in
the selection rule of `Search.Config` and in the leaf evaluator the caller passes:

- UCT (Kocsis and Szepesvári 2006) selects by the UCB1 score of `Bandits.ValueState.ucbScores`
  and evaluates a new leaf by the return of one uniformly random rollout (`rolloutEvaluator`);
- AlphaZero (Silver et al. 2018) selects by the PUCT score
  `Q(s, a) + c P(s, a) √N(s) / (1 + N(s, a))` (`puctScores`), with the priors `P` and the leaf
  value of a policy-value network (`TorchLean.NN.RL.Search.AlphaZero`), and mixes Dirichlet noise
  into the root priors (`Config.rootNoise`).

Each node is a bandit over the actions, as in UCT: its `Bandits.ValueState` holds the visit count
and the mean backed-up return of every action, and a simulation's backup is
`Bandits.ValueState.update`, the incremental mean of the bandit chapter. An edge's return is
`backup`, the `RL.discountedBackup` of its reward and of the child's return, negated first in a
two-player zero-sum game (`Game.zeroSum`), where every value is that of the player to move. The
rollout return and the self-play outcomes of AlphaZero are `returns`, the same backup folded from
the right over the steps, so the tree, the rollouts and the training targets agree.
`TorchLean.NN.RL.Search.Properties` proves that `returns` is the discounted sum of the rewards, with
alternating signs in a zero-sum game, and that `visitPolicy` and `mixPrior` give distributions.

A simulation descends from the root by the selection rule over the legal actions (`Game.legal`;
ties go to the lowest index), steps the environment model at the first untried edge, evaluates the
new node unless the step terminated, and backs the value up the path. A truncated step gives a
leaf that keeps its evaluation and is not expanded, and a descent that uses up `maxDepth` at a node
already in the tree backs up that node's evaluation. Unvisited actions have value `0` under PUCT.
UCT tries the untried legal actions of a node first, in order, and scores the others by UCB1 only
once every legal action has been tried: `ValueState.ucbScores` gives an untried action a large but
finite bonus, which a large enough value of a tried one can exceed. The search is a pure function of
the state and the seed: simulation `k`
evaluates its leaf with key `Random.keyOf seed (k + 1)`, the root with `Random.keyOf seed 0`, and
the root noise draws from `Random.keyOf (Random.streamOf seed 1) 0`.

References:
- Kocsis and Szepesvári, "Bandit Based Monte-Carlo Planning" (2006), ECML 2006, Section 2 (UCT):
  https://doi.org/10.1007/11871842_29
- Browne et al., "A Survey of Monte Carlo Tree Search Methods" (2012), IEEE Transactions on
  Computational Intelligence and AI in Games 4(1):1-43, Algorithms 2 and 3 (UCT, negamax backup):
  https://doi.org/10.1109/TCIAIG.2012.2186810
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play" (2018), Science 362(6419):1140-1144, and its supplementary Methods (PUCT,
  Dirichlet root noise): https://doi.org/10.1126/science.aar6404
- Rosin, "Multi-armed bandits with episode context" (2011), Annals of Mathematics and Artificial
  Intelligence 61(3):203-230 (PUCB): https://doi.org/10.1007/s10472-011-9258-6
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Search

open Bandits (ValueState)

section Backup

variable {α : Type} [Add α] [Mul α] [Neg α]

/-- The value of a child as its parent sees it: negated in a two-player zero-sum game. -/
def childValue (zeroSum : Bool) (value : α) : α :=
  if zeroSum then -value else value

/-- The return of an edge with `reward` into a child of return `value`, from the player who
moved: `discountedBackup reward gamma (childValue zeroSum value) done`. -/
def backup (zeroSum : Bool) (gamma reward value : α) (done : Bool) : α :=
  discountedBackup reward gamma (childValue zeroSum value) done

/-- The return from every step of `steps`, the pairs of a reward and whether the step terminated,
each from the player who moved there: `backup` folded from the right from `bootstrap`, the value
after the last step. -/
def returns (zeroSum : Bool) (gamma : α) : List (α × Bool) → α → List α
  | [], _ => []
  | (reward, done) :: rest, bootstrap =>
      let later := returns zeroSum gamma rest bootstrap
      backup zeroSum gamma reward (later.headD bootstrap) done :: later

end Backup

section Distributions

variable {α : Type} [Storage α] [Context α]

/-- The visit counts of the root as a distribution: count over the total, and uniform when no
action has been visited. -/
def visitPolicy {n : Nat} (visits : Tensor Nat [n]) : Tensor α [n] :=
  let total := ((List.finRange n).map visits.getScalar).sum
  Tensor.ofFn fun i =>
    if total = 0 then Algebraic.divNat 1 n else Algebraic.divNat (visits.getScalar i : α) total

/-- `(1 - fraction) * prior + fraction * noise` at every action, the root priors of AlphaZero with
Dirichlet `noise`. -/
def mixPrior {n : Nat} (fraction : α) (prior noise : Tensor α [n]) : Tensor α [n] :=
  Tensor.ofFn fun i => (1 - fraction) * prior.getScalar i + fraction * noise.getScalar i

end Distributions

/-- The selection rule of a tree search. -/
inductive Rule where
  /-- UCB1, `Q(s, a) + c √(log (N(s) + 1) / N(s, a))` (`Bandits.ValueState.ucbScores`), with
  exploration `c`. -/
  | ucb (exploration : Float)
  /-- PUCT, `Q(s, a) + c P(s, a) √N(s) / (1 + N(s, a))`, with exploration `c`. -/
  | puct (exploration : Float)
deriving Repr, Inhabited

/-- The settings of a search. The defaults are UCT's, with the `c = √2` of Kocsis and Szepesvári
for returns in `[0, 1]`. -/
structure Config where
  /-- The number of simulations from the root. -/
  simulations : Nat := 100
  /-- The selection rule. -/
  rule : Rule := .ucb (Float.sqrt 2)
  /-- The Dirichlet concentration and the mixing fraction of the root noise, or `none`. AlphaZero
  takes the fraction `0.25` and a concentration inversely proportional to the number of legal
  moves, `0.3` for chess. -/
  rootNoise : Option (Float × Float) := none
  /-- The largest number of edges a simulation descends. -/
  maxDepth : Nat := 1000
deriving Repr, Inhabited

/-- A game for the search: a deterministic environment model with `n` actions, the legal actions
of every state, the discount and whether two players alternate in a zero-sum game, every reward
then going to the player who moved. -/
structure Game (State Observation : Type) (n : Nat) where
  /-- The environment model. -/
  env : Env State (Fin n) Observation Float
  /-- Whether an action is legal in a state. -/
  legal : State → Fin n → Bool
  /-- The discount factor. -/
  gamma : Float := 1
  /-- Whether two players alternate in a zero-sum game. -/
  zeroSum : Bool := true

/-- A leaf evaluator: the priors over the actions and the value of the player to move, at a state
and a key, as an action of the monad `m`: a pure function at the default `Id`, or an `IO` action
such as a network evaluated on its device (`AlphaZero.Agent.evaluate`). -/
abbrev Evaluator (State : Type) (n : Nat) (m : Type → Type := Id) :=
  State → UInt64 → m (Tensor Float [n] × Float)

/-- The legal action of the largest score, the lowest index among ties, or `none` when no action
is legal. The scores are compared in their own type, such as `Nat` visit counts, which a conversion
to `Float` would merge from `2 ^ 53` on. -/
def argmaxLegal {β : Type} [LT β] [DecidableLT β] {n : Nat} (legal : Fin n → Bool)
    (score : Fin n → β) : Option (Fin n) :=
  (List.finRange n).foldl (fun best i =>
    if !legal i then best
    else match best with
      | none => some i
      | some j => if score i > score j then some i else some j) none

/-- The legal actions of a state, in order. -/
def legalActions {n : Nat} (legal : Fin n → Bool) : List (Fin n) :=
  (List.finRange n).filter legal

/-- `prior` restricted to the legal actions and renormalized, negative entries counted as `0`;
uniform over the legal actions when the restricted prior has no mass. -/
def legalPrior {n : Nat} (legal : Fin n → Bool) (prior : Tensor Float [n]) : Tensor Float [n] :=
  let weight := fun i => if legal i then max 0 (prior.getScalar i) else 0
  let total := (List.finRange n).foldl (fun total i => total + weight i) 0
  let count := (legalActions legal).length
  Tensor.ofFn fun i =>
    if total > 0 then weight i / total
    else if legal i then 1 / count.toFloat else 0

/-- The PUCT score of every action of a node with `stats` and `prior`. -/
def puctScores {n : Nat} (exploration : Float) (stats : ValueState Float n)
    (prior : Tensor Float [n]) : Fin n → Float :=
  let visits := (ValueState.pulls stats).toFloat
  fun i =>
    stats.values.getScalar i + exploration * prior.getScalar i * Float.sqrt visits /
      (1 + (stats.counts.getScalar i).toFloat)

/-- A uniformly random legal action at entry `linearIndex` of `key`, or `none`. -/
def randomLegal {n : Nat} (legal : Fin n → Bool) (key : UInt64) (linearIndex : Nat) :
    Option (Fin n) :=
  let actions := legalActions legal
  if actions.isEmpty then none
  else actions[Random.sampleNat key linearIndex actions.length]?

/-- UCT's evaluator: uniform priors and the return of a uniformly random rollout of at most
`maxSteps` steps, `returns` of its rewards from `0`. A rollout that a truncation, the `maxSteps`
limit or a position without legal moves stops counts the rest of the game as `0`, since it has no
value estimate to bootstrap from. -/
def rolloutEvaluator {State Observation : Type} {n : Nat} (game : Game State Observation n)
    (maxSteps : Nat := 1000) : Evaluator State n := fun state key => Id.run do
  let mut current := state
  let mut steps : Array (Float × Bool) := #[]
  for k in [0:maxSteps] do
    match randomLegal (game.legal current) key k with
    | none => break
    | some action =>
        let result := game.env.step current action
        steps := steps.push (result.reward, result.terminated)
        if result.isDone then
          break
        current := result.state
  let value := (returns game.zeroSum game.gamma steps.toList 0).headD 0
  (Tensor.ofFn fun _ => 1, value)

/-- An edge of the tree: the child node, the reward and whether the step terminated. -/
structure Edge where
  /-- The index of the child in the tree. -/
  child : Nat
  /-- The reward of the step. -/
  reward : Float
  /-- Whether the step terminated the episode. -/
  terminated : Bool
deriving Inhabited

/-- A node of the tree. -/
structure Node (State : Type) (n : Nat) where
  /-- The state of the node. -/
  state : State
  /-- Whether the node is not expanded: the step into it ended the episode. -/
  leaf : Bool
  /-- The evaluation of the node when it was added, `0` after a termination. -/
  estimate : Float
  /-- The legal priors of the node. -/
  prior : Tensor Float [n]
  /-- The visit counts and mean returns of the actions. -/
  stats : ValueState Float n
  /-- The edge of every tried action. -/
  children : Array (Option Edge)

/-- The outcome of a search: the visit counts and mean returns of the root's actions and the
number of nodes built. -/
structure Result (n : Nat) where
  /-- The root's visit counts. -/
  visits : Tensor Nat [n]
  /-- The root's mean returns. -/
  values : Tensor Float [n]
  /-- The number of nodes of the tree. -/
  nodes : Nat

/-- The legal action of the most visits, the lowest index among ties. -/
def Result.bestAction {n : Nat} (result : Result n) (legal : Fin n → Bool) : Option (Fin n) :=
  argmaxLegal legal result.visits.getScalar

/-- Dirichlet noise of concentration `concentration` over the legal actions, from normalized gamma
draws at `key`. -/
def dirichletLegal {n : Nat} (legal : Fin n → Bool) (concentration : Float) (key : UInt64) :
    Tensor Float [n] :=
  legalPrior legal <| Tensor.ofFn fun i =>
    if legal i then Random.gammaScalar key i.val concentration else 0

/-- Run `config.simulations` simulations of `config.rule` from `state`, evaluating leaves with
`evaluate` in the monad `m` (`Id` for a pure evaluator, so `Id.run` gives the result), and return
the root statistics. The search calls `evaluate` once for the root and once for every new leaf that
does not terminate, in that order, and is otherwise pure. -/
def run {m : Type → Type} [Monad m] {State Observation : Type} {n : Nat}
    (game : Game State Observation n) (config : Config)
    (evaluate : Evaluator State n m) (state : State) (seed : Nat) : m (Result n) := do
  let legalAt := fun s => legalPrior (game.legal s)
  let rootPrior := legalAt state (← evaluate state (Random.keyOf seed 0)).1
  let rootPrior := match config.rootNoise with
    | none => rootPrior
    | some (concentration, fraction) =>
        let noiseKey := Random.keyOf (Random.streamOf seed 1) 0
        mixPrior fraction rootPrior (dirichletLegal (game.legal state) concentration noiseKey)
  let root : Node State n :=
    { state, leaf := false, estimate := 0, prior := rootPrior, stats := ValueState.init,
      children := Array.replicate n none }
  let mut tree : Array (Node State n) := #[root]
  for simulation in [0:config.simulations] do
    let mut index := 0
    let mut path : Array (Nat × Fin n × Float × Bool) := #[]
    let mut value : Float := 0
    for _ in [0:config.maxDepth] do
      let some node := tree[index]? | break
      if node.leaf then
        value := node.estimate
        break
      let score := match config.rule with
        | .ucb exploration =>
            let scores := ValueState.ucbScores node.stats exploration
            fun i => scores.getScalar i
        | .puct exploration => puctScores exploration node.stats node.prior
      let untried := match config.rule with
        | .ucb _ => (legalActions (game.legal node.state)).find? fun i =>
            node.stats.counts.getScalar i == 0
        | .puct _ => none
      match untried <|> argmaxLegal (game.legal node.state) score with
      | none => break
      | some action =>
          match node.children[action.val]?.join with
          | some edge =>
              path := path.push (index, action, edge.reward, edge.terminated)
              index := edge.child
              -- The child's evaluation, backed up if the depth runs out here.
              value := (tree[edge.child]?.map (·.estimate)).getD 0
          | none =>
              let result := game.env.step node.state action
              path := path.push (index, action, result.reward, result.terminated)
              let (prior, estimate) ←
                if result.terminated then pure (Tensor.ofFn fun _ => 0, 0)
                else evaluate result.state (Random.keyOf seed (simulation + 1))
              value := estimate
              let child := tree.size
              tree := tree.push
                { state := result.state, leaf := result.isDone, estimate,
                  prior := legalAt result.state prior, stats := ValueState.init,
                  children := Array.replicate n none }
              tree := tree.modify index fun parent =>
                { parent with
                  children := parent.children.set! action.val
                    (some { child, reward := result.reward, terminated := result.terminated }) }
              break
    for (node, action, reward, terminated) in path.reverse do
      value := backup game.zeroSum game.gamma reward value terminated
      tree := tree.modify node fun parent =>
        { parent with stats := ValueState.update parent.stats action value }
  let stats := (tree[0]?.map (·.stats)).getD ValueState.init
  return { visits := stats.counts, values := stats.values, nodes := tree.size }

end Search
end RL
end TorchLean

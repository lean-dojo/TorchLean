/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.MDP

/-!
# GridWorld (Lean-native finite RL environment)

A small deterministic **GridWorld** environment in TorchLean's *spec* layer, with two views: a
`RL.Env` whose observations are the latent states, and a deterministic discounted `RL.MDP` on the
flattened finite state space `Fin (height * width)`.

The grid is a Lean-native testbed for RL algorithm development and proofs. It is small enough that
proofs about its transitions stay short, and its views have the shape of the objects in standard
RL theory.

References (high-level context only):
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 3
  (gridworld examples, discounted returns, Bellman operators).
- Puterman, *Markov Decision Processes* (1994), Chapters 6–7 (finite discounted MDPs).
- Gymnasium and TorchRL are useful API reference points for the environment/rollout shape:
  https://gymnasium.farama.org/ and https://pytorch.org/rl/
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL
open TorchLean

open TorchLean.Tensor

/-!
## Environment Dynamics

Dynamics are deterministic and border-clamped: a move that would leave the grid keeps that
coordinate unchanged.

Reward and termination, under `Rewards` that are sparse by default:
- At the goal, a step stays at the goal with `terminated = true` and reward `0`, under every
  `Rewards`.
- Elsewhere, a step yields reward `toGoal` (`0` for the sparse rewards) if the successor is the
  goal and `move state next` (`-1`) otherwise, and `terminated` holds iff the successor is the goal.
- `truncated` is always `false`, since the environment has no time limit.
-/

/-- A small deterministic GridWorld with a start cell, goal cell, and discount factor, with rewards
and discount in the scalar type `α`: `ℝ` for proofs, `Float` to run. -/
structure GridWorld (α : Type) (width height : Nat) where
  /-- Initial state returned by `reset`. -/
  start : Fin height × Fin width
  /-- Terminal goal cell. -/
  goal : Fin height × Fin width
  /-- Discount factor $\gamma$ used by induced MDP views. -/
  discount : α

namespace GridWorld

variable {α : Type} {width height : Nat}

/-- A GridWorld state, represented by its row and column. -/
abbrev State (width height : Nat) : Type := Fin height × Fin width

/-- A four-neighborhood GridWorld action. -/
abbrev Action : Type := Fin 4

namespace Action

/-- Move one row upward. -/
def up : Action := ⟨0, by decide⟩

/-- Move one row downward. -/
def down : Action := ⟨1, by decide⟩

/-- Move one column to the left. -/
def left : Action := ⟨2, by decide⟩

/-- Move one column to the right. -/
def right : Action := ⟨3, by decide⟩

end Action

/-- The next row when moving one step up (saturating at `0`). -/
def rowUp (row : Fin height) : Fin height :=
  ⟨row.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le row.val 1) row.isLt⟩

/-- The next row when moving one step down (clamped at `height-1`). -/
def rowDown (row : Fin height) : Fin height :=
  if h : row.val + 1 < height then
    ⟨row.val + 1, h⟩
  else
    row

/-- The next column when moving one step left (saturating at `0`). -/
def colLeft (col : Fin width) : Fin width :=
  ⟨col.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le col.val 1) col.isLt⟩

/-- The next column when moving one step right (clamped at `width-1`). -/
def colRight (col : Fin width) : Fin width :=
  if h : col.val + 1 < width then
    ⟨col.val + 1, h⟩
  else
    col

/-- Deterministic successor state (border-clamped). -/
def nextState (state : State width height) (action : Action) : State width height :=
  if action = Action.up then
    (rowUp (height := height) state.1, state.2)
  else if action = Action.down then
    (rowDown (height := height) state.1, state.2)
  else if action = Action.left then
    (state.1, colLeft (width := width) state.2)
  else
    (state.1, colRight (width := width) state.2)

/-- The rewards of the steps that start off the goal: `toGoal` for a step onto the goal and
`move state next` for a step from `state` to a successor `next` off the goal. A step at the goal
pays `0` under every `Rewards`. -/
structure Rewards (α : Type) (width height : Nat) where
  /-- Reward of a step onto the goal. -/
  toGoal : α
  /-- Reward of a step from a state to its successor, neither of them the goal. -/
  move : State width height → State width height → α

/-- The sparse rewards of the spec: `0` for a step onto the goal and `-1` for any other step. -/
def Rewards.sparse [Zero α] [One α] [Neg α] : Rewards α width height :=
  { toGoal := 0
    move := fun _ _ => -1 }

/-- A step onto the goal pays `0` under the sparse rewards. -/
@[simp] theorem Rewards.sparse_toGoal [Zero α] [One α] [Neg α] :
    (Rewards.sparse : Rewards α width height).toGoal = 0 :=
  rfl

/-- A step off the goal pays `-1` under the sparse rewards. -/
@[simp] theorem Rewards.sparse_move [Zero α] [One α] [Neg α] (state next : State width height) :
    (Rewards.sparse : Rewards α width height).move state next = -1 :=
  rfl

/-- One deterministic step under `rewards`, the sparse rewards by default, returning reward and
termination flags. -/
def step [Zero α] [One α] [Neg α] (gw : GridWorld α width height) (state : State width height)
    (action : Action) (rewards : Rewards α width height := .sparse) :
    RL.StepResult (State width height) α :=
  if _hGoal : state = gw.goal then
    { state := state
      reward := 0
      terminated := true
      truncated := false }
  else
    let next := nextState (width := width) (height := height) state action
    if _hNextGoal : next = gw.goal then
      { state := next
        reward := rewards.toGoal
        terminated := true
        truncated := false }
    else
      { state := next
        reward := rewards.move state next
        terminated := false
        truncated := false }

/-- `RL.Env` view of GridWorld under `rewards`, with observations equal to latent states. -/
def toEnv [Zero α] [One α] [Neg α] (gw : GridWorld α width height)
    (rewards : Rewards α width height := .sparse) :
    RL.Env (State width height) Action (State width height) α :=
  { initialState := gw.start
    observe := id
    step := fun state action => gw.step state action rewards }

/-!
## Finite-state MDP View

The discounted MDP view flattens the coordinate state through the equivalence
`Fin height × Fin width ≃ Fin (height * width)`. It is mathlib's row-major `finProdFinEquiv`, which
sends `(row, col)` to `col + width * row`.
-/

/-- Flatten a `(row,col)` grid coordinate into `Fin (height * width)`. -/
def encode (pos : State width height) : Fin (height * width) :=
  (finProdFinEquiv (m := height) (n := width)) pos

/-- Unflatten a `Fin (height * width)` state index into a `(row,col)` grid coordinate. -/
def decode (i : Fin (height * width)) : State width height :=
  (finProdFinEquiv (m := height) (n := width)).symm i

/-- The 4×4 layout the widget examples draw, from the start `(0, 0)` to the goal `(3, 3)`. The
widgets do not read the discount, so it is `0`. -/
def cornerToCorner : GridWorld ℝ 4 4 :=
  { start := (⟨0, by decide⟩, ⟨0, by decide⟩)
    goal := (⟨3, by decide⟩, ⟨3, by decide⟩)
    discount := 0 }

/-- Deterministic discounted MDP view of GridWorld under `rewards` on the flattened states: the
transition is the successor of `step`. -/
def toMDP [Zero α] [One α] [Neg α] (gw : GridWorld α width height)
    (rewards : Rewards α width height := .sparse) :
    RL.MDP α (Fin (height * width)) Action (Fin (height * width)) :=
  { initialState := encode (width := width) (height := height) gw.start
    transition := fun state action =>
      encode (width := width) (height := height)
        (gw.step (decode (width := width) (height := height) state) action rewards).state
    reward := fun state action =>
      (gw.step (decode (width := width) (height := height) state) action rewards).reward
    terminated := fun state action =>
      (gw.step (decode (width := width) (height := height) state) action rewards).terminated
    discount := gw.discount }

end GridWorld
end TorchLeanExamples.Models.RL

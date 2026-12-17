/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json
public import TorchLean.NN.RL.MDP
public import TorchLean.NN.CLI.Command
public import TorchLean.NN.CLI.Training

/-!
# Value iteration on Gymnasium's FrozenLake

`bench_frozenlake` runs `RL.MDP.valueIteration` on the transition table of Gymnasium's slippery
4 × 4 FrozenLake (`scripts/datasets/prepare_bench_data.py frozenlake` writes it from
`env.unwrapped.P`: one row `[state, action, next, prob, reward, terminal]` per transition, 152
rows).

The table becomes an `RL.MDP Float (Fin 16) (Fin 4) Transitions`, whose transition from a state and
an action is the list of its `(next, probability)` pairs, with the law `TransitionLaw` that sums the
probabilities times the next values in the table's order. Gymnasium marks a transition terminal
when it enters a hole or the goal, and from a hole or the goal every action loops back with reward
`0`. The MDP marks the pairs of those states terminal, so their value is their reward `0` and a
transition into them adds `0`, which is Gymnasium's convention.

`--metrics-out DIR` writes `log.jsonl` (the value of the start state after every 100 sweeps) and
`result.json`: the value of the start state, its binary64 bits, the bits of the whole table, the
bits of the discount as parsed, and the median time of a sweep. The budget is `--sweeps N`; the
other replay flags (`--save-init`, `--batch-order`, `--steps`) are not accepted.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.FrozenLake
open TorchLean TorchLean.RL Lean

/-- The `(next state, probability)` pairs of one state-action pair. -/
abbrev Transitions := Array (Fin 16 × Float)

/-- The expected next value: the probabilities times the next values, summed in the table's
order from `0`. -/
instance : TransitionLaw Transitions (Fin 16) Float where
  expect row values := row.foldl (fun acc (next, p) => acc + p * values next) 0

/-- One row of the table. -/
structure Row where
  state : Fin 16
  action : Fin 4
  next : Fin 16
  prob : Float
  reward : Float
  terminal : Bool

/-- Read the table's rows from Gymnasium's JSON. -/
def readRows (path : System.FilePath) : IO (Array Row) := do
  let j ← IO.ofExcept <| Json.parse (← IO.FS.readFile path)
  let rows ← IO.ofExcept <| j.getObjValAs? (Array (Array Json)) "rows"
  rows.mapM fun r => do
    let nat (i : Nat) : IO Nat := IO.ofExcept <| (r.getD i default).getNat?
    let float (i : Nat) : IO Float := IO.ofExcept <| fromJson? (α := Float) (r.getD i default)
    let fin {n : Nat} (i : Nat) : IO (Fin n) := do
      let v ← nat i
      if h : v < n then pure ⟨v, h⟩ else throw <| IO.userError s!"{path}: index {v} out of range"
    pure { state := ← fin 0, action := ← fin 1, next := ← fin 2, prob := ← float 3
           reward := ← float 4, terminal := (← nat 5) != 0 }

/-- The MDP of the table with discount `γ`. A state is terminal when all its rows are terminal
self-loops (a hole or the goal). The reward of a pair is the probabilities times the rewards,
summed in the table's order. -/
def mdp (rows : Array Row) (γ : Float) : MDP Float (Fin 16) (Fin 4) Transitions :=
  let rowsOf (s : Fin 16) (a : Fin 4) := rows.filter fun r => r.state == s && r.action == a
  let absorbing (s : Fin 16) :=
    (rows.filter (·.state == s)).all fun r => r.terminal && r.next == s
  { initialState := 0
    transition := fun s a => (rowsOf s a).map fun r => (r.next, r.prob)
    reward := fun s a => (rowsOf s a).foldl (fun acc r => acc + r.prob * r.reward) 0
    terminated := fun s _ => absorbing s
    discount := γ }

/-- The command's flags. -/
structure Flags where
  table : System.FilePath
  discount : Float
  sweeps : Nat
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (table, args) ← CLI.takePathFlag args "table"
    (default := "data/frozenlake/frozenlake_4x4.json")
  let (discount, args) ← CLI.takePositiveFloatFlag args "bench_frozenlake" "discount"
    (default := 0.99)
  let (sweeps, args) ← CLI.takePositiveNatFlag args "bench_frozenlake" "sweeps" (default := 2000)
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
    (saveInit := false) (batchOrder := false) (steps := false)
  pure ({ table, discount, sweeps, protocol }, args)

/-- Run `flags.sweeps` sweeps of value iteration from zero. -/
def run (flags : Flags) : IO Unit := do
  let rows ← readRows flags.table
  let mdp := mdp rows flags.discount
  let metrics ← flags.protocol.openLog "bench-out" (warmup := 0)
  let table ← IO.mkRef (Tensor.ofFn fun _ => 0 : ValueFunction Float 16)
  for sweep in [0:flags.sweeps] do
    -- The "loss" of a sweep is the new value of the start state.
    let start ← metrics.update sweep do
      let v := mdp.valueIteration (← table.get) 1
      table.set v
      pure (Tensor.getScalar v 0)
    if (sweep + 1) % 100 == 0 then metrics.eval (sweep + 1) [("value", start)]
  let values ← table.get
  let start := Tensor.getScalar values 0
  let bits := String.intercalate ", " <|
    (List.finRange 16).map fun s => toString (Tensor.getScalar values s).toBits.toNat
  metrics.finish "bench_frozenlake" flags.sweeps [("value", start)]
    [("value_bits", toString start.toBits.toNat), ("table_bits", s!"[{bits}]"),
     ("discount_bits", toString flags.discount.toBits.toNat), ("rows", toString rows.size)]
  IO.println s!"bench_frozenlake: {flags.sweeps} sweeps, value of the start {start}"

/-- `bench_frozenlake`. -/
def main (args : List String) : IO UInt32 := CLI.exitOnError do
  let (flags, rest) ← CLI.orThrow "bench_frozenlake" (parse args)
  CLI.requireNoArgs "bench_frozenlake" rest
  run flags
  pure 0

end TorchLeanExamples.Bench.FrozenLake

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Hopfield.Convergence
public import TorchLean.NN.Models.Hopfield.Dynamics
public import TorchLeanTest.Harness

/-!
# Hopfield networks: updates, energies, sweeps and Hebbian recall

`TorchLean.Hopfield` over `ℚ` and over `Float` against NumPy, with the values from
`scripts/checks/classical_reference.py hopfield`, run with NumPy 2.5.0 on
`numpy.random.default_rng(19)`. The five-unit network has symmetric integer weights in quarters
with zero diagonal and thresholds in quarters, so every net input and energy is a multiple of
`1/8` below `2⁴`, exact in binary64, and the two scalars must give the same answers exactly.

* Forward: at each of the 32 states, `energy` and `pluses`, and at each unit `net` and `updateAt`,
  are the script's.
* The theorems at the states: each of the 160 updates changes the energy by
  `-(x' - x_u) (net - θ_u)` (`energy_updateAt_delta`) and never raises it (`energy_updateAt_le`).
  At the 8 ties, where the net input equals the threshold, the energy stays
  (`energy_updateAt_eq_of_net_eq`) and a changed unit turns on (`pluses_updateAt_eq_succ`); every
  other change lowers it (`energy_updateAt_lt_of_net_ne`).
* Sweeps: `cycleUpdate` from each state reaches the script's fixed point after the script's
  number of sweeps, at most `2⁵` (`exists_fixedPoint_le_pow`), each sweep lowering the energy or
  keeping it and raising `pluses` (`cycleUpdate_progress`), and every unit is stable there.
  `trajectory` follows a random schedule of 40 updates through the script's states without raising
  the energy (`energy_trajectory_succ_le`, `energy_trajectory_le_start`), and under the cyclic
  schedule every five of its steps are one sweep.
* Hypotheses: two units with antisymmetric weights, and one unit that inhibits itself, cycle with
  period two at a constant energy, so the progress of `cycleUpdate_progress` fails without symmetry
  or without the zero diagonal.
* Learning: `hebbian` stores three orthogonal patterns of sixteen units in the script's weights.
  At each pattern the net input is `16 - 3 = 13` times it, so each is stable, at the energy
  `-16 · 13 / 2 = -104`. A corruption of `k` units moves a net input by at most `2 · 3 · k`, so
  sweeps return to the pattern from all 48 one-unit and all 360 two-unit corruptions, and from
  1490 of the 1680 three-unit ones, always at a fixed point and with progress. One pattern of
  eight units stored alone gives the energy `(8 - m²) / 2` at overlap `m`, lowest, `-28`, at the
  pattern and its negation only.

The states are Boolean, so there is no gradient to check, and nothing here runs on CUDA.
-/

@[expose] public section

namespace TorchLeanTest.Models.Hopfield

open TorchLean.Hopfield
open TorchLeanTest.Harness (expect)

/-! The tables that `classical_reference.py hopfield` prints. -/

section Reference

/-- Four times the weights of the five-unit network, symmetric with zero diagonal. -/
def weightsTimesFour : Array (Array Int) :=
  #[#[0, -1, -1, 4, -1], #[-1, 0, -4, -1, -2], #[-1, -4, 0, 3, -2], #[4, -1, 3, 0, 4],
    #[-1, -2, -2, 4, 0]]

/-- Four times its thresholds. -/
def thresholdsTimesFour : Array Int := #[0, -1, 1, 2, 1]

/-- Four times the net input of each unit at each state, where state `k` has unit `i` on when bit
`i` of `k` is set. -/
def netsTimesFour : Array (Array Int) :=
  #[#[-1, 8, 4, -10, 1], #[-1, 6, 2, -2, -1], #[-3, 8, -4, -12, -3], #[-3, 6, -6, -4, -5],
    #[-3, 0, 4, -4, -3], #[-3, -2, 2, 4, -5], #[-5, 0, -4, -6, -7], #[-5, -2, -6, 2, -9],
    #[7, 6, 10, -10, 9], #[7, 4, 8, -2, 7], #[5, 6, 2, -12, 5], #[5, 4, 0, -4, 3],
    #[5, -2, 10, -4, 5], #[5, -4, 8, 4, 3], #[3, -2, 2, -6, 1], #[3, -4, 0, 2, -1],
    #[-3, 4, 0, -2, 1], #[-3, 2, -2, 6, -1], #[-5, 4, -8, -4, -3], #[-5, 2, -10, 4, -5],
    #[-5, -4, 0, 4, -3], #[-5, -6, -2, 12, -5], #[-7, -4, -8, 2, -7], #[-7, -6, -10, 10, -9],
    #[5, 2, 6, -2, 9], #[5, 0, 4, 6, 7], #[3, 2, -2, -4, 5], #[3, 0, -4, 4, 3], #[3, -6, 6, 4, 5],
    #[3, -8, 4, 12, 3], #[1, -6, -2, 2, 1], #[1, -8, -4, 10, -1]]

/-- Eight times the energy of each state. -/
def energiesTimesEight : Array Int :=
  #[-4, 0, -40, -28, -16, -4, -20, 0, 44, 16, 16, -4, 8, -12, 12, 0, -4, 8, -24, -4, 0, 20, 12, 40,
    12, -8, 0, -12, -8, -20, 12, 8]

/-- The state after updating each unit of each state. -/
def updates : Array (Array Nat) :=
  #[#[0, 2, 4, 0, 16], #[0, 3, 5, 1, 1], #[2, 2, 2, 2, 2], #[2, 3, 3, 3, 3], #[4, 6, 4, 4, 4],
    #[4, 5, 5, 13, 5], #[6, 6, 2, 6, 6], #[6, 5, 3, 15, 7], #[9, 10, 12, 0, 24],
    #[9, 11, 13, 1, 25], #[11, 10, 14, 2, 26], #[11, 11, 11, 3, 27], #[13, 12, 12, 4, 28],
    #[13, 13, 13, 13, 29], #[15, 12, 14, 6, 30], #[15, 13, 11, 15, 15], #[16, 18, 16, 16, 16],
    #[16, 19, 17, 25, 1], #[18, 18, 18, 18, 2], #[18, 19, 19, 27, 3], #[20, 20, 16, 28, 4],
    #[20, 21, 17, 29, 5], #[22, 20, 18, 30, 6], #[22, 21, 19, 31, 7], #[25, 26, 28, 16, 24],
    #[25, 27, 29, 25, 25], #[27, 26, 26, 18, 26], #[27, 27, 27, 27, 27], #[29, 28, 28, 28, 28],
    #[29, 29, 29, 29, 29], #[31, 28, 26, 30, 30], #[31, 29, 27, 31, 15]]

/-- The number of the 160 updates whose net input equals the threshold. -/
def ties : Nat := 8

/-- The fixed point that sweeps from each state reach. -/
def fixedPoints : Array Nat :=
  #[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 29, 29, 29, 29, 2, 2, 2, 2, 2, 2, 2, 2, 27, 27, 27, 27, 29,
    29, 29, 29]

/-- The number of sweeps from each state that change it. -/
def sweeps : Array Nat :=
  #[1, 1, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 0, 1, 0, 1, 1]

/-- A random schedule of 40 units to update. -/
def schedule : Array Nat :=
  #[3, 3, 4, 2, 3, 2, 3, 3, 1, 4, 1, 0, 3, 0, 2, 3, 0, 2, 2, 3, 2, 2, 2, 2, 0, 4, 4, 1, 1, 3, 4, 2,
    1, 0, 2, 0, 2, 4, 3, 2]

/-- The states along the schedule from state `0`. -/
def schedulePath : Array Nat :=
  #[0, 0, 0, 16, 16, 16, 16, 16, 16, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

/-- Three orthogonal patterns of sixteen units, `1` for a unit that is on: rows of the
Sylvester-Hadamard matrix of order 16 with the columns permuted and the signs flipped at random. -/
def patterns : Array (Array Nat) :=
  #[#[0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
    #[1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    #[1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0]]

/-- Their Hebbian weights, the sum of the outer products of the `±1` patterns with the diagonal
zeroed. -/
def hebbianWeights : Array (Array Int) :=
  #[#[0, 1, -1, -1, -1, -1, -1, 1, 1, -3, 1, -1, -3, 3, 1, 1],
    #[1, 0, -3, -3, 1, 1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 3],
    #[-1, -3, 0, 3, -1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -3],
    #[-1, -3, 3, 0, -1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -3],
    #[-1, 1, -1, -1, 0, -1, 3, -3, 1, 1, 1, -1, 1, -1, -3, 1],
    #[-1, 1, -1, -1, -1, 0, -1, 1, -3, 1, -3, 3, 1, -1, 1, 1],
    #[-1, 1, -1, -1, 3, -1, 0, -3, 1, 1, 1, -1, 1, -1, -3, 1],
    #[1, -1, 1, 1, -3, 1, -3, 0, -1, -1, -1, 1, -1, 1, 3, -1],
    #[1, -1, 1, 1, 1, -3, 1, -1, 0, -1, 3, -3, -1, 1, -1, -1],
    #[-3, -1, 1, 1, 1, 1, 1, -1, -1, 0, -1, 1, 3, -3, -1, -1],
    #[1, -1, 1, 1, 1, -3, 1, -1, 3, -1, 0, -3, -1, 1, -1, -1],
    #[-1, 1, -1, -1, -1, 3, -1, 1, -3, 1, -3, 0, 1, -1, 1, 1],
    #[-3, -1, 1, 1, 1, 1, 1, -1, -1, 3, -1, 1, 0, -3, -1, -1],
    #[3, 1, -1, -1, -1, -1, -1, 1, 1, -3, 1, -1, -3, 0, 1, 1],
    #[1, -1, 1, 1, -3, 1, -3, 3, -1, -1, -1, 1, -1, 1, 0, -1],
    #[1, 3, -3, -3, 1, 1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 0]]

/-- Twice the energy of each pattern. -/
def patternEnergiesTimesTwo : Array Int := #[-208, -208, -208]

/-- How many of the 48 one-unit, the 360 two-unit and the 1680 three-unit corruptions of the
patterns sweep back to their pattern. -/
def recovered : Array Nat := #[48, 360, 1490]

end Reference

/-- The state whose unit `i` is on when bit `i` of `index` is set, the script's `hop_state`. -/
def stateOf (n index : Nat) : State n := fun i => index.testBit i.val

/-- The index of a state, the script's `hop_index`. -/
def indexOf {n : Nat} (s : State n) : Nat :=
  (List.finRange n).foldl (fun acc i => if s i then acc + 2 ^ i.val else acc) 0

/-- Two states agree at every unit. -/
def isSameState {n : Nat} (s t : State n) : Bool := (List.finRange n).all fun i => s i == t i

/-- The state whose unit `i` is `values[i]`. A read costs one array lookup. -/
def ofValues {n : Nat} (values : Array Bool) : State n := fun i => values[i.val]!

/-- `s` with the units in `units` flipped. -/
def flip {n : Nat} (s : State n) (units : List Nat) : State n := fun i =>
  if units.contains i.val then !s i else s i

/-- The stored patterns, unit `i` of pattern `μ` on when `patterns[μ][i]` is `1`. -/
def stored : Fin 3 → State 16 := fun μ i => (patterns[μ.val]!)[i.val]! == 1

/-- The first eight units of the first pattern, stored alone. -/
def single : Fin 1 → State 8 := fun _ i => (patterns[0]!)[i.val]! == 1

section Checks

variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Zero α] [One α] [Neg α] [LE α] [LT α]
  [DecidableRel ((· ≤ ·) : α → α → Prop)] [DecidableRel ((· < ·) : α → α → Prop)] [BEq α]
  [ToString α]

/-- The five-unit network in the scalar `α`, from the tables in quarters. -/
def network (ofInt : Int → α) : Params α 5 where
  W i j := ofInt (weightsTimesFour[i.val]!)[j.val]! / ofInt 4
  θ i := ofInt thresholdsTimesFour[i.val]! / ofInt 4

/-- The units of `cycleUpdate p (ofValues values)`, with the state read back from an array after
each `updateAt`. Lean compiles a definition whose type ends in `State n` with the unit as one more
argument, so the state it returns is recomputed at every read. A read of the state after `k`
updates of `n` units, each reading its input state `n + 1` times, costs about `(n + 1) ^ k`
lookups, and this keeps it at `n + 1`. -/
def sweep {n : Nat} (p : Params α n) (values : Array Bool) : Array Bool :=
  (List.finRange n).foldl (fun values u => Array.ofFn (updateAt p (ofValues values) u)) values

/-- The states before each sweep from `s` until a sweep changes nothing, at most `limit` sweeps. -/
def settle {n : Nat} (p : Params α n) (s : State n) (limit : Nat) : Array (State n) := Id.run do
  let mut path := #[s]
  let mut current := Array.ofFn s
  for _ in [0:limit] do
    let next := sweep p current
    if next == current then break
    path := path.push (ofValues next)
    current := next
  return path

/-- Each sweep along `path` lowers the energy, or keeps it and raises `pluses`. -/
def isProgressing {n : Nat} (p : Params α n) (path : Array (State n)) : Bool :=
  (List.range (path.size - 1)).all fun k =>
    let (s, t) := (path[k]!, path[k + 1]!)
    decide (energy p t < energy p s) || (energy p t == energy p s && pluses s < pluses t)

/-- On every state of the five-unit network, `net`, `updateAt`, `energy` and `pluses` are the
script's; each update changes the energy as `energy_updateAt_delta` says; the sweeps reach the
script's fixed points with progress at each sweep; and `trajectory` follows the script's schedule
and, under the cyclic schedule, the sweeps. -/
def checkNetwork (scalar : String) (ofInt : Int → α) : IO Unit := do
  let p := network ofInt
  let mut tiesSeen := 0
  for k in [0:32] do
    let s := stateOf 5 k
    expect s!"{scalar}: energy of state {k} is {energy p s}"
      (energy p s == ofInt energiesTimesEight[k]! / ofInt 8)
    expect s!"pluses of state {k}" (pluses s == (Nat.toDigits 2 k).count '1')
    expect s!"{scalar}: the sweep of state {k} is not `cycleUpdate`"
      (isSameState (ofValues (sweep p (Array.ofFn s))) (cycleUpdate p s))
    for u in List.finRange 5 do
      let x := net p s u
      expect s!"{scalar}: net input of unit {u} at state {k} is {x}"
        (x == ofInt (netsTimesFour[k]!)[u.val]! / ofInt 4)
      let s' := updateAt p s u
      expect s!"{scalar}: update of unit {u} at state {k} gives {indexOf s'}"
        (indexOf s' == (updates[k]!)[u.val]!)
      -- `energy_updateAt_delta`, `energy_updateAt_le`, `energy_updateAt_eq_of_net_eq` and
      -- `energy_updateAt_lt_of_net_ne` at this state and unit.
      let delta := energy p s' - energy p s
      let x' := act (α := α) (decide (p.θ u ≤ x))
      expect s!"{scalar}: energy change {delta} at unit {u} of state {k}"
        (delta == -(x' - actVec (α := α) s u) * (x - p.θ u) && decide (delta ≤ 0))
      if x == p.θ u then
        tiesSeen := tiesSeen + 1
        expect s!"{scalar}: tie at unit {u} of state {k}"
          (delta == 0 && (isSameState s' s || pluses s' == pluses s + 1))
      else if !isSameState s' s then
        expect s!"{scalar}: flip away from the threshold at unit {u} of state {k}"
          (decide (delta < 0))
  expect s!"{scalar}: {tiesSeen} ties, expected {ties}" (tiesSeen == ties)
  for k in [0:32] do
    let path := settle p (stateOf 5 k) (2 ^ 5 + 1)
    let fixed := path.back!
    expect s!"{scalar}: state {k} settles at {indexOf fixed} after {path.size - 1} sweeps"
      (indexOf fixed == fixedPoints[k]! && path.size - 1 == sweeps[k]! &&
        path.size - 1 ≤ 2 ^ 5)
    expect s!"{scalar}: fixed point of state {k} is stable"
      ((List.finRange 5).all fun u => isSameState (updateAt p fixed u) fixed)
    expect s!"{scalar}: sweeps from state {k} make no progress" (isProgressing p path)
  -- `trajectory` runs at most five steps from a state read back from an array, as `sweep` does
  -- for `updateAt`: step `k` is `k % 5` steps from step `k - k % 5`.
  let useq : Nat → Fin 5 := fun k => Fin.ofNat 5 schedule[k]!
  let start := stateOf 5 0
  let mut anchor := Array.ofFn start
  let mut previous := energy p start
  for k in [0:schedulePath.size] do
    let shifted : Nat → Fin 5 := fun t => useq (k - k % 5 + t)
    let s := trajectory p shifted (ofValues anchor) (k % 5)
    expect s!"{scalar}: step {k} of the schedule is {indexOf s}" (indexOf s == schedulePath[k]!)
    expect s!"{scalar}: energy rises at step {k} of the schedule"
      (decide (energy p s ≤ energy p start) && decide (energy p s ≤ previous))
    previous := energy p s
    if k % 5 == 4 then anchor := Array.ofFn (trajectory p shifted (ofValues anchor) 5)
  for k in [0:32] do
    let mut values := Array.ofFn (stateOf 5 k)
    for j in [0:4] do
      let s := ofValues values
      expect s!"{scalar}: five cyclic steps from sweep {j} of state {k} are not a sweep"
        (isSameState (trajectory p (fun t => Fin.ofNat 5 t) s 5) (cycleUpdate p s))
      values := Array.ofFn (cycleUpdate p s)

/-- Unit `0` copies unit `1`, and unit `1` copies the negation of unit `0`. -/
def antisymmetric : Params α 2 := { W := ![![0, 1], ![-1, 0]], θ := ![0, 0] }

/-- One unit that inhibits itself. -/
def selfInhibiting : Params α 1 := { W := ![![-1]], θ := ![0] }

/-- Without symmetry, or without the zero diagonal, the sweep cycles with period two at a constant
energy, and the progress of `cycleUpdate_progress` fails. -/
def checkHypotheses (scalar : String) : IO Unit := do
  let p := antisymmetric (α := α)
  let path := settle p (stateOf 2 0) 6
  expect s!"{scalar}: antisymmetric sweeps {path.toList.map indexOf}"
    (path.toList.map indexOf == [0, 2, 1, 2, 1, 2, 1])
  expect s!"{scalar}: antisymmetric energies"
    (path.all fun s => energy p s == 0)
  expect s!"{scalar}: antisymmetric sweeps progress" (!isProgressing p (path.extract 1 3))
  let q := selfInhibiting (α := α)
  let path := settle q (stateOf 1 0) 4
  expect s!"{scalar}: self-inhibiting sweeps {path.toList.map indexOf}"
    (path.toList.map indexOf == [0, 1, 0, 1, 0])
  expect s!"{scalar}: self-inhibiting energies"
    (path.all fun s => energy q s == energy q (stateOf 1 0))
  expect s!"{scalar}: self-inhibiting sweeps progress" (!isProgressing q path)

/-- `hebbian` stores the patterns in the script's weights; at each pattern the net input is `13`
times it, so the pattern is stable, at the script's energy; sweeps return to it from every one-unit
and two-unit corruption and from the script's count of three-unit ones, always at a fixed point and
with progress; one pattern alone gives the closed-form energy. -/
def checkHebbian (scalar : String) (ofInt : Int → α) : IO Unit := do
  let p := hebbian (α := α) stored
  for i in List.finRange 16 do
    expect s!"{scalar}: threshold of unit {i}" (p.θ i == 0)
    for j in List.finRange 16 do
      expect s!"{scalar}: Hebbian weight {i} {j} is {p.W i j}"
        (p.W i j == ofInt (hebbianWeights[i.val]!)[j.val]!)
  for μ in List.finRange 3 do
    let ξ := stored μ
    expect s!"{scalar}: net input at pattern {μ}"
      ((List.finRange 16).all fun u => net p ξ u == ofInt 13 * actVec ξ u)
    expect s!"{scalar}: pattern {μ} is not stable"
      ((List.finRange 16).all fun u => isSameState (updateAt p ξ u) ξ)
    expect s!"{scalar}: energy of pattern {μ} is {energy p ξ}"
      (energy p ξ == ofInt patternEnergiesTimesTwo[μ.val]! / ofInt 2 && energy p ξ == ofInt (-104))
  let after (i : Nat) := List.range' (i + 1) (15 - i)
  let corruptions : List (List (List Nat)) :=
    [(List.range 16).map ([·]),
      (List.range 16).flatMap fun i => (after i).map ([i, ·]),
      (List.range 16).flatMap fun i => (after i).flatMap fun j => (after j).map ([i, j, ·])]
  let mut counts := #[]
  for units in corruptions do
    let mut count := 0
    for μ in List.finRange 3 do
      for flipped in units do
        let path := settle p (flip (stored μ) flipped) (2 ^ 16 + 1)
        expect s!"{scalar}: no fixed point from pattern {μ} flipped at {flipped}"
          (path.size - 1 ≤ 2 ^ 16 && (List.finRange 16).all fun u =>
            isSameState (updateAt p path.back! u) path.back!)
        expect s!"{scalar}: sweeps from pattern {μ} flipped at {flipped} make no progress"
          (isProgressing p path)
        if isSameState path.back! (stored μ) then count := count + 1
    counts := counts.push count
  expect s!"{scalar}: recovered {counts}, expected {recovered}" (counts == recovered)
  expect s!"{scalar}: recovered {counts} of 48, 360 and 1680 corruptions"
    (counts[0]! == 48 && counts[1]! == 360 && counts[2]! < 1680)
  let q := hebbian (α := α) single
  let ξ := single 0
  for k in [0:256] do
    let s := stateOf 8 k
    let overlap := (List.finRange 8).foldl (fun acc i => acc + actVec (α := α) ξ i * actVec s i) 0
    expect s!"{scalar}: energy of state {k} under one pattern is {energy q s}"
      (energy q s == (ofInt 8 - overlap * overlap) / ofInt 2)
    expect s!"{scalar}: state {k} is a minimum under one pattern"
      ((energy q s == ofInt (-28)) == (isSameState s ξ || isSameState s (flip ξ (List.range 8))))

end Checks

/-- Run every check over `ℚ` and over `Float`. -/
def run : IO Unit := do
  checkNetwork "ℚ" (fun z : Int => (z : ℚ))
  checkNetwork "Float" Float.ofInt
  checkHypotheses (α := ℚ) "ℚ"
  checkHypotheses (α := Float) "Float"
  checkHebbian "ℚ" (fun z : Int => (z : ℚ))
  checkHebbian "Float" Float.ofInt
  IO.println "hopfield: updates, energies, sweeps and Hebbian recall over ℚ and Float: ok"

end TorchLeanTest.Models.Hopfield
